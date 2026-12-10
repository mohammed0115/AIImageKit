"""Classical image features with a fixed length, for training tabular models on images.

Every family returns the same number of values for any input size (>= 1 x 1 pixel), with
stable names ``feat.<family>.<name>``, rounded to 6 decimal places. The input is uint8 BGR
(or grey); everything except the ``size`` family is computed on a *working image*: the
input resized so that its longer side is ``WORK_SIDE`` (256) pixels, keeping the aspect
ratio (area interpolation when shrinking, bilinear when enlarging). That bounds the cost
(about the same for a thumbnail and a 50 MP photo once decoded) and makes the values
comparable across image sizes.

Families (``FEATURE_FAMILIES``):

- ``color`` (24): CIELAB (D65, sRGB) mean and standard deviation of L*, a*, b* divided by
  100; mean chroma / 100; the share of chromatic pixels (chroma > 10); an 8-bin histogram
  of L* over [0, 100] (shares, sum 1); an 8-bin hue histogram (45-degree bins from the a*
  axis) of the chromatic pixels as shares of *all* pixels (sum = chromatic share).
- ``texture`` (10): rotation-invariant uniform local binary patterns (8 neighbours of the
  3 x 3 square, codes 0-8 for uniform patterns and 9 for the rest) over the grey working
  image, as shares (sum 1). After Ojala, Pietikainen and Maenpaa (2002), with the square
  instead of the interpolated circle.
- ``edges`` (10): Sobel gradient of the grey working image, magnitude scaled to [0, ~1.41]
  (divided by 4 x 255): mean magnitude, edge density (share of pixels with magnitude
  > 0.1), and an 8-bin histogram of unsigned orientation (22.5-degree bins from the
  horizontal gradient) weighted by magnitude (sum 1, all 0 for a flat image).
- ``hog`` (144): histogram of oriented gradients (Dalal and Triggs 2005, OpenCV
  ``HOGDescriptor``) of the grey image resized to 64 x 64 (aspect ratio not kept): 16 x 16
  cells, 2 x 2 cells per block, 4 non-overlapping blocks, 9 orientation bins, L2-Hys block
  normalisation (values in [0, 1]).
- ``size`` (3): log2 of the decoded width, height and width / height. Not a default: size
  often differs between labels for reasons unrelated to the content (capture devices,
  sources), and a model then learns the capture instead of the content.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from ..color.convert import bgr_u8_to_lab
from ..core.exceptions import InvalidImageError, InvalidParameterError
from ..core.types import FloatArray

#: Longer side of the working image (pixels).
WORK_SIDE = 256
#: Side of the square grey image the HOG family is computed on.
HOG_SIDE = 64
#: Decimal places every feature value is rounded to.
DECIMALS = 6
#: Chroma (CIELAB units) above which a pixel counts as chromatic.
CHROMA_MIN = 10.0
#: Scaled gradient magnitude above which a pixel counts as an edge.
EDGE_MIN = 0.1


@dataclass(frozen=True)
class FeatureFamily:
    """One selectable family of features: its value names (without the ``feat.<family>.``
    prefix), what it measures and how its values are normalised."""

    name: str
    names: tuple[str, ...]
    description: str
    normalisation: str

    @property
    def dims(self) -> int:
        return len(self.names)

    @property
    def columns(self) -> tuple[str, ...]:
        """Full column names ``feat.<family>.<name>``."""
        return tuple(f"feat.{self.name}.{n}" for n in self.names)


FEATURE_FAMILIES: dict[str, FeatureFamily] = {
    f.name: f
    for f in (
        FeatureFamily(
            "color",
            (
                "l_mean",
                "l_std",
                "a_mean",
                "a_std",
                "b_mean",
                "b_std",
                "chroma_mean",
                "chromatic_share",
                *(f"l_hist_{i}" for i in range(8)),
                *(f"hue_hist_{i}" for i in range(8)),
            ),
            "CIELAB (D65, sRGB) statistics and histograms of the working image",
            "L*, a*, b* and chroma in CIELAB units / 100 (L* in [0, 1], a* and b* about "
            "[-1.3, 1.3]); shares in [0, 1]; l_hist sums to 1, hue_hist to chromatic_share",
        ),
        FeatureFamily(
            "texture",
            tuple(f"lbp_{i}" for i in range(10)),
            "rotation-invariant uniform LBP (8 neighbours, 3 x 3 square) of the grey working "
            "image; lbp_0..lbp_8 uniform codes by number of brighter-or-equal neighbours, "
            "lbp_9 all non-uniform codes",
            "shares of pixels in [0, 1], sum 1",
        ),
        FeatureFamily(
            "edges",
            ("grad_mean", "edge_density", *(f"orient_hist_{i}" for i in range(8))),
            "Sobel gradient of the grey working image: mean magnitude, share of edge pixels, "
            "magnitude-weighted unsigned orientation histogram (22.5-degree bins)",
            "magnitude / (4 x 255) in [0, 1.42]; edge_density in [0, 1]; orient_hist sums "
            "to 1 (all 0 for a flat image)",
        ),
        FeatureFamily(
            "hog",
            tuple(f"hog_{i:03d}" for i in range(144)),
            "OpenCV HOG of the grey image resized to 64 x 64: 16 x 16 cells, 2 x 2 cells per "
            "block, 4 non-overlapping blocks, 9 orientation bins",
            "L2-Hys per block (clipped at 0.2, renormalised), values in [0, 1]",
        ),
        FeatureFamily(
            "size",
            ("log2_width", "log2_height", "log2_aspect"),
            "decoded (upright) width, height and width / height",
            "log2 of the pixel counts and of the ratio",
        ),
    )
}
#: Families computed when none are named (``size`` is opt-in, see the module docstring).
DEFAULT_FAMILIES: tuple[str, ...] = ("color", "texture", "edges", "hog")


def check_families(families: Iterable[str]) -> tuple[str, ...]:
    """Validate family names; returns them in the canonical ``FEATURE_FAMILIES`` order."""
    if isinstance(families, str):
        raise InvalidParameterError("families must be a sequence of names, not one string")
    given = list(families)
    unknown = sorted({str(f) for f in given} - set(FEATURE_FAMILIES))
    if unknown:
        raise InvalidParameterError(
            f"unknown feature families {unknown}; known: {list(FEATURE_FAMILIES)}"
        )
    if len(set(given)) != len(given):
        raise InvalidParameterError("feature families must not repeat")
    return tuple(f for f in FEATURE_FAMILIES if f in given)


def feature_names(families: Iterable[str] = DEFAULT_FAMILIES) -> tuple[str, ...]:
    """Column names ``feat.<family>.<name>`` of the families, in canonical order."""
    return tuple(c for f in check_families(families) for c in FEATURE_FAMILIES[f].columns)


# ---- the families ---------------------------------------------------------------------------


def _working(bgr: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    h, w = bgr.shape[:2]
    scale = WORK_SIDE / max(h, w)
    if scale == 1.0:
        return bgr
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    out: npt.NDArray[np.uint8] = np.asarray(
        cv2.resize(bgr, size, interpolation=interp), dtype=np.uint8
    ).reshape(size[1], size[0], 3)
    return out


def _shares(values: npt.NDArray[np.int64], bins: int, total: float) -> FloatArray:
    counts = np.bincount(values.ravel(), minlength=bins)[:bins].astype(np.float64)
    out: FloatArray = counts / total
    return out


def _color(work: npt.NDArray[np.uint8]) -> FloatArray:
    lab = bgr_u8_to_lab(work).reshape(-1, 3)
    n = float(lab.shape[0])
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    chromatic = chroma > CHROMA_MIN
    stats = [
        lab[:, 0].mean(),
        lab[:, 0].std(),
        lab[:, 1].mean(),
        lab[:, 1].std(),
        lab[:, 2].mean(),
        lab[:, 2].std(),
        chroma.mean(),
    ]
    l_bins = np.clip((lab[:, 0] / 12.5).astype(np.int64), 0, 7)
    hue = np.mod(np.arctan2(lab[chromatic, 2], lab[chromatic, 1]), 2 * np.pi)
    hue_bins = np.clip((hue / (np.pi / 4)).astype(np.int64), 0, 7)
    return np.concatenate(
        [
            np.array(stats) / 100.0,
            [chromatic.sum() / n],
            _shares(l_bins, 8, n),
            _shares(hue_bins, 8, n),
        ]
    )


#: Neighbour offsets of the 3 x 3 square, in circular order.
_RING = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def _texture(gray: npt.NDArray[np.uint8]) -> FloatArray:
    h, w = gray.shape
    pad = np.pad(gray.astype(np.int16), 1, mode="edge")
    centre = pad[1:-1, 1:-1]
    bits = np.stack(
        [pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] >= centre for dy, dx in _RING]
    ).astype(np.int8)
    ones = bits.sum(axis=0, dtype=np.int64)
    transitions = np.abs(bits - np.roll(bits, 1, axis=0)).sum(axis=0)
    codes = np.where(transitions <= 2, ones, 9)
    return _shares(codes, 10, float(h * w))


def _edges(gray: npt.NDArray[np.uint8]) -> FloatArray:
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    gx64 = np.asarray(gx, dtype=np.float64)
    gy64 = np.asarray(gy, dtype=np.float64)
    mag = np.hypot(gx64, gy64) / (4.0 * 255.0)
    theta = np.mod(np.arctan2(gy64, gx64), np.pi)
    bins = np.clip((theta / (np.pi / 8)).astype(np.int64), 0, 7)
    hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=8)[:8]
    total = float(hist.sum())
    orient = hist / total if total > 0 else np.zeros(8)
    return np.concatenate([[mag.mean(), float((mag > EDGE_MIN).mean())], orient])


_BLOCK = (HOG_SIDE // 2, HOG_SIDE // 2)
_HOG = cv2.HOGDescriptor((HOG_SIDE, HOG_SIDE), _BLOCK, _BLOCK, (16, 16), 9)


def _hog(gray: npt.NDArray[np.uint8]) -> FloatArray:
    h, w = gray.shape
    interp = cv2.INTER_AREA if max(h, w) >= HOG_SIDE else cv2.INTER_LINEAR
    small = np.ascontiguousarray(cv2.resize(gray, (HOG_SIDE, HOG_SIDE), interpolation=interp))
    out: FloatArray = np.asarray(_HOG.compute(small), dtype=np.float64).ravel()
    if out.shape != (FEATURE_FAMILIES["hog"].dims,):
        raise InvalidParameterError(f"unexpected HOG length {out.shape}")  # pragma: no cover
    return out


def _size(height: int, width: int) -> FloatArray:
    return np.array([np.log2(width), np.log2(height), np.log2(width / height)])


def _as_bgr(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    arr = np.asarray(image)
    if arr.dtype != np.uint8 or arr.size == 0:
        raise InvalidImageError(f"expected a non-empty uint8 image, got {arr.dtype} {arr.shape}")
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise InvalidImageError(f"expected H x W x 3 (BGR) or H x W image, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def feature_vector(
    image: npt.NDArray[np.uint8], families: Iterable[str] = DEFAULT_FAMILIES
) -> FloatArray:
    """The features of one uint8 BGR (or grey) image as a float64 vector, in the order of
    ``feature_names(families)``, rounded to ``DECIMALS`` places. Deterministic."""
    fams = check_families(families)
    bgr = _as_bgr(image)
    parts: list[FloatArray] = []
    work = _working(bgr) if any(f != "size" for f in fams) else bgr
    gray = np.asarray(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    for fam in fams:
        if fam == "color":
            parts.append(_color(work))
        elif fam == "texture":
            parts.append(_texture(gray))
        elif fam == "edges":
            parts.append(_edges(gray))
        elif fam == "hog":
            parts.append(_hog(gray))
        else:
            parts.append(_size(*bgr.shape[:2]))
    if not parts:
        return np.zeros(0)
    vec = np.round(np.concatenate(parts), DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0
    out: FloatArray = vec.astype(np.float64)
    return out


def extract_features(
    image: npt.NDArray[np.uint8], families: Iterable[str] = DEFAULT_FAMILIES
) -> dict[str, float]:
    """The features of one image as ``{"feat.<family>.<name>": value}`` (canonical order)."""
    fams = check_families(families)
    vec = feature_vector(image, fams)
    return dict(zip(feature_names(fams), (float(v) for v in vec), strict=True))
