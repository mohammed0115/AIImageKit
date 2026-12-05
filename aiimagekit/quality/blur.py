"""Sharpness / blur.

Two reference-free measures:

* **Re-blur score**, after Crete, Dolmiere, Ladret, Nicolas, "The blur effect" (SPIE 2007):
  blur the image again along a line and measure how much neighbour-difference energy
  survives. A sharp image loses most of it, an already blurred one almost none. It carries
  the verdict. 0 = at least as sharp as an ideal one-pixel step, 1 = no detail left.
* **Variance of the Laplacian** (Pech-Pacheco et al., ICPR 2000): reported for reference; it
  scales with texture contrast, so no fixed threshold suits every subject.

Changes to the paper's recipe (D-006, D-034), each fixing a measured failure:

* Four directions (horizontal, vertical, both diagonals); the diagonals catch diagonal motion
  blur. Directions with almost no structure (mean neighbour difference below 10 % of the
  strongest direction, e.g. stripes seen along the stripes) are skipped instead of counted;
  the score is the worst measured direction, so motion blur in any direction is caught.
* The re-blur is a sampled **Gaussian** line (default sigma 0.7 px; diagonal taps are
  sqrt 2 apart, so their sigma in taps is divided by sqrt 2), not the paper's 9-tap box. A box
  has nulls and sign flips in its frequency response: a blurred pattern whose period is near
  the box length is wiped out by the re-blur and reads as sharp (RVI-001). A Gaussian's
  response falls monotonically with frequency, and the small sigma makes any content without
  detail finer than about 7 px period read as blurred.
* The re-blurred image is rounded back to the input's integer grey levels. Otherwise a
  heavily blurred 8-bit image, whose remaining neighbour differences are quantisation steps,
  is compared with a smooth float re-blur and reads as sharp.
* The raw ratio is normalised so that an ideal step scores 0: ``(r - w0) / (1 - w0)``, clipped
  to [0, 1], where ``w0`` is the centre tap (the exact raw ratio of an isolated step).
* Direction and anisotropy are read at a coarser re-blur (sigma 2.5 px), where the diagonal
  and axis samplings agree; the verdict uses the fine scale.
* Image-level guards: an image whose 0.1-99.9 % grey range is under 3 levels is **flat**
  (no structure; score None, verdict NOT_MEASURED). An image with structure but fewer than
  ``max(32, 1e-4 * pixels)`` horizontal or vertical neighbour steps of 4 grey levels or more
  has **no detail above quantisation** and scores 1.0 (blurred).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import BoolArray, GrayImage, Measurement, Verdict, as_gray, region_mask

_DIRECTIONS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))  # (dy, dx)
#: Image-plane angle of each direction in degrees (x right, y down).
_ANGLES: tuple[int, ...] = (0, 90, 45, 135)
#: Default re-blur sigma in pixels for the score and verdict (D-034).
DEFAULT_REBLUR_SIGMA = 0.7
#: Re-blur sigma for the worst direction and anisotropy (about the paper's 9-tap box, D-034).
DIRECTION_SIGMA = 2.5
#: Grey range (0.1-99.9 percentile) below which the image is flat: nothing to judge.
FLAT_RANGE = 3.0
#: A neighbour step of at least this many grey levels is detail above 8-bit quantisation.
DETAIL_STEP = 4.0
#: At least ``max(DETAIL_MIN_PIXELS, DETAIL_MIN_FRACTION * pixels)`` such steps are needed.
DETAIL_MIN_PIXELS = 32
DETAIL_MIN_FRACTION = 1e-4
#: A direction whose mean neighbour difference is below this share of the strongest
#: direction's has no structure of its own and is skipped.
DIRECTION_MIN_SHARE = 0.1
#: Motion blur (D-048): coarse-scale anisotropy above this ...
MOTION_ANISOTROPY = 0.15
#: ... and the worst fine-scale direction below this. A directional texture (lines, stripes)
#: has no detail at all along its lines, so that direction scores ~1.0 (measured >= 0.98 on
#: blurred line textures at 0, 30 and 45 degrees); linear motion over isotropic detail leaves
#: some (<= 0.72 measured, 9 to 31 px motion). Heuristic: a single image cannot always tell
#: the two apart (limitations L2).
MOTION_MAX_ALONG = 0.95


def _line_kernel(dy: int, dx: int, sigma: float) -> tuple[npt.NDArray[Any], float]:
    """Sampled, normalised Gaussian along (dy, dx) and its centre tap."""
    s = sigma / math.sqrt(2) if dy and dx else sigma  # diagonal taps are sqrt(2) apart
    r = max(1, math.ceil(3 * s))
    t = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (t / s) ** 2)
    w /= w.sum()
    kern = np.zeros((2 * r + 1, 2 * r + 1), dtype=np.float32)
    for i, ti in enumerate(range(-r, r + 1)):
        kern[r + dy * ti, r + dx * ti] = w[i]
    return kern, float(w[r])


def _neighbour_diff(img: npt.NDArray[Any], dy: int, dx: int) -> npt.NDArray[Any]:
    h, w = img.shape
    y0, y1 = 0, h - dy
    x0, x1 = max(0, -dx), w - max(0, dx)
    a = img[y0:y1, x0:x1]
    b = img[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
    out: npt.NDArray[Any] = np.abs(b - a)
    return out


def _pair_mask(region: BoolArray, dy: int, dx: int) -> BoolArray:
    """Neighbour pairs (as laid out by ``_neighbour_diff``) with both pixels in ``region``."""
    m = region.astype(np.float32)
    out: BoolArray = _neighbour_diff(m, dy, dx) == 0
    h, w = region.shape
    a = region[0 : h - dy, max(0, -dx) : w - max(0, dx)]
    out &= a
    return out


def _reblur_direction(
    gray: npt.NDArray[Any],
    d_orig: npt.NDArray[Any],
    dy: int,
    dx: int,
    sigma: float,
    sel: BoolArray | None = None,
) -> float:
    kern, w0 = _line_kernel(dy, dx, sigma)
    reblurred = np.round(cv2.filter2D(gray, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT_101))
    d_reblur = _neighbour_diff(reblurred, dy, dx)
    both = np.minimum(d_orig, d_reblur)
    if sel is not None:
        both, d_orig = both[sel], d_orig[sel]
    kept = float(both.sum(dtype=np.float64))
    raw = kept / float(d_orig.sum(dtype=np.float64))
    return min(1.0, max(0.0, (raw - w0) / (1.0 - w0)))


def _check_sigma(sigma: float) -> None:
    if not 0.5 <= sigma <= 5.0:
        raise InvalidParameterError("re-blur sigma must be in [0.5, 5] pixels")


def reblur_directions(
    gray: GrayImage,
    sigma: float = DEFAULT_REBLUR_SIGMA,
    region: BoolArray | None = None,
    min_detail_fraction: float = 0.0,
) -> dict[int, float | None]:
    """Re-blur score per direction (angle in degrees -> score, None = no structure there).

    A flat image gives None in every direction; an image without detail above quantisation
    gives 1.0 in every direction (see the module docstring). ``region`` (boolean mask of the
    image's shape) limits every statistic to neighbour pairs inside it (the re-blur itself
    still sees the surrounding pixels); an empty region gives None. With
    ``min_detail_fraction`` > 0, fewer neighbour steps of >= ``DETAIL_STEP`` levels than that
    share of the judged pixels gives None (too little texture to judge, D-044) instead of 1.0.
    """
    _check_sigma(sigma)
    if not 0.0 <= min_detail_fraction < 1.0:
        raise InvalidParameterError("min_detail_fraction must be in [0, 1)")
    g = np.asarray(as_gray(gray), dtype=np.float32)
    inside: BoolArray | None = None
    if region is not None:
        inside = np.asarray(region, dtype=bool)
        if inside.shape != g.shape:
            raise InvalidParameterError(f"region shape {inside.shape} != image {g.shape}")
        if not inside.any():
            return dict.fromkeys(_ANGLES)
    vals = g if inside is None else g[inside]
    lo, hi = np.percentile(vals, [0.1, 99.9])
    if hi - lo < FLAT_RANGE:
        return dict.fromkeys(_ANGLES)
    diffs = [_neighbour_diff(g, dy, dx) for dy, dx in _DIRECTIONS]
    sels = [None if inside is None else _pair_mask(inside, dy, dx) for dy, dx in _DIRECTIONS]
    judged = [d if s is None else d[s] for d, s in zip(diffs, sels, strict=True)]
    if any(j.size == 0 for j in judged):
        return dict.fromkeys(_ANGLES)
    n_px = vals.size
    steps = max(int(np.count_nonzero(j >= DETAIL_STEP)) for j in judged[:2])
    if min_detail_fraction > 0.0 and steps < min_detail_fraction * n_px:
        return dict.fromkeys(_ANGLES)
    if steps < max(DETAIL_MIN_PIXELS, DETAIL_MIN_FRACTION * n_px):
        return dict.fromkeys(_ANGLES, 1.0)
    means = [float(j.mean(dtype=np.float64)) for j in judged]
    floor = DIRECTION_MIN_SHARE * max(means)
    return {
        ang: _reblur_direction(g, d, dy, dx, sigma, s) if m >= floor else None
        for ang, (dy, dx), d, s, m in zip(_ANGLES, _DIRECTIONS, diffs, sels, means, strict=True)
    }


def reblur_score(
    gray: GrayImage, sigma: float = DEFAULT_REBLUR_SIGMA, region: BoolArray | None = None
) -> float | None:
    """Re-blur score in [0, 1]: 0 sharp, 1 blurred / no detail; None for a flat image."""
    scores = [s for s in reblur_directions(gray, sigma, region).values() if s is not None]
    return max(scores) if scores else None


def laplacian_variance(gray: GrayImage) -> float:
    lap = cv2.Laplacian(np.asarray(as_gray(gray), dtype=np.float32), cv2.CV_32F, ksize=3)
    return float(np.var(np.asarray(lap, dtype=np.float64)))


@dataclass(frozen=True)
class BlurReport:
    score: Measurement
    laplacian_variance: float
    #: Direction (degrees) with the worst score: the likely motion direction.
    worst_direction_deg: int | None
    #: Worst minus best directional score; large (> ~0.15) suggests motion blur, small defocus.
    anisotropy: float
    #: True when the score was measured inside a region only.
    region: bool = False
    #: Fine-scale score per direction (degrees -> score; None = no structure there).
    directions: Mapping[int, float | None] = field(default_factory=dict)

    @property
    def motion_likely(self) -> bool:
        """Blur fails, is directional (anisotropy > ``MOTION_ANISOTROPY``) and the blurred
        direction still has some detail (fine score < ``MOTION_MAX_ALONG``): consistent with
        linear motion rather than a directional texture (D-048)."""
        fine = [v for v in self.directions.values() if v is not None]
        return (
            self.verdict is Verdict.FAIL
            and self.anisotropy > MOTION_ANISOTROPY
            and bool(fine)
            and max(fine) < MOTION_MAX_ALONG
        )

    @property
    def verdict(self) -> Verdict:
        return self.score.verdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "score": self.score.to_dict(),
            "laplacian_variance": round(self.laplacian_variance, 4),
            "worst_direction_deg": self.worst_direction_deg,
            "anisotropy": round(self.anisotropy, 6),
            "region": self.region,
            "directions": {
                str(k): None if v is None else round(v, 6)
                for k, v in sorted(self.directions.items())
            },
            "motion_likely": self.motion_likely,
        }


def assess_blur(
    gray: GrayImage,
    max_score: float = 0.5,
    sigma: float = DEFAULT_REBLUR_SIGMA,
    direction_sigma: float = DIRECTION_SIGMA,
    region: BoolArray | tuple[int, int, int, int] | None = None,
    min_detail_fraction: float = 0.0,
) -> BlurReport:
    """Blur verdict: FAIL above ``max_score``; NOT_MEASURED for a flat image (no structure).

    The score (verdict) is the worst direction at the fine ``sigma``. Direction and anisotropy
    come from the coarser ``direction_sigma``: at sub-pixel re-blur the diagonals (taps
    sqrt 2 apart) are sampled differently from the axes and read systematically sharper, which
    would fake anisotropy under isotropic defocus (D-034).
    """
    if not 0.0 < max_score <= 1.0:  # 1.0: the score never exceeds 1, the verdict is off
        raise InvalidParameterError("max_score must be in (0, 1]")
    gray = as_gray(gray)  # BGR is accepted like in the other checks (luma, to_gray)
    inside = None if region is None else region_mask((gray.shape[0], gray.shape[1]), region)
    fine_dirs = reblur_directions(gray, sigma, inside, min_detail_fraction)
    fine = [v for v in fine_dirs.values() if v is not None]
    coarse = {
        a: v
        for a, v in reblur_directions(gray, direction_sigma, inside, min_detail_fraction).items()
        if v is not None
    }
    score = max(fine) if fine else None
    worst_dir: int | None = None
    aniso = 0.0
    if coarse:
        aniso = max(coarse.values()) - min(coarse.values())
        if aniso > 0.0:
            worst_dir = max(coarse, key=lambda a: (coarse[a], -a))
    return BlurReport(
        score=Measurement("blur.reblur_score", score, max_score),
        laplacian_variance=laplacian_variance(gray),
        worst_direction_deg=worst_dir,
        anisotropy=aniso,
        region=region is not None,
        directions=fine_dirs,
    )
