"""Illuminant estimation without a colour chart (statistical colour constancy).

Every method assumes something about the *scene*, not the camera, and is only as good as
that assumption. All of them work on *linear* sRGB (light adds and scales linearly there),
exclude clipped and near-black pixels, and return the illuminant as a unit-length linear RGB
vector plus diagnostics that say whether the scene fits the assumption:

* ``grey_world``      - the average reflectance is achromatic (Buchsbaum 1980): ``mean(f)``;
* ``white_patch``     - the brightest surface is white (Land's retinex / max-RGB); here the
  robust variant takes a high per-channel percentile instead of the single maximum;
* ``shades_of_grey``  - the Minkowski p-norm of the image is achromatic (Finlayson and
  Trezzi 2004): ``mean(f**p) ** (1/p)``; p=1 is grey-world, p -> inf is max-RGB;
* ``grey_edge``       - the average reflectance *difference* is achromatic (van de Weijer,
  Gevers and Gijsenij 2007), first order: Minkowski p-norm of the Gaussian-smoothed
  gradient magnitude per channel.

Without a chart the answer is an *estimate of the light's colour*, never a measurement of
any surface: a scene dominated by one colour pulls every method towards that colour. Such
scenes are flagged (low chromaticity spread, few edges) and too-few-pixel scenes are refused.

Accuracy is reported with the angular error used across the colour-constancy literature
(e.g. Gehler et al. 2008 and its re-processing by Shi and Funt; Hordley and Finlayson 2006
for the summary statistics; Finlayson and Zakizadeh 2014 for the reproduction error).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidImageError, InvalidParameterError
from ..core.types import BoolArray, FloatArray, Measurement, Verdict, worst
from .convert import srgb_decode, srgb_decode_u8
from .measure import Region, _mask

#: Every chart-free result carries this: it neutralises the estimated light, it does not
#: make colour absolutely accurate (OD-B; see docs/limitations.md L15).
ACCURACY_NOTE = (
    "relative: chart-free estimate of the light's colour; neutralises a cast but does not "
    "guarantee absolute (colorimetric) accuracy; use a colour chart for that"
)


class IlluminantMethod(StrEnum):
    GREY_WORLD = "grey_world"
    WHITE_PATCH = "white_patch"
    SHADES_OF_GREY = "shades_of_grey"
    GREY_EDGE = "grey_edge"


@dataclass(frozen=True)
class IlluminantThresholds:
    """Limits that decide whether a scene fits a method's assumption (provisional)."""

    #: Spread (RMS) of rg chromaticity over the used pixels or edges; below it the scene is
    #: close to one colour and every estimate is that colour, not the light.
    min_chroma_spread: float = 0.02
    #: Fraction of (in-region) pixels with a channel at its maximum code value.
    max_clipped_fraction: float = 0.05
    #: Refuse below this many usable pixels.
    min_pixels: int = 64
    #: grey-edge: fraction of usable pixels whose luminance gradient is above
    #: ``edge_level`` (linear units per pixel after smoothing).
    min_edge_fraction: float = 0.01
    edge_level: float = 0.005


@dataclass(frozen=True)
class IlluminantParams:
    """Method parameters (defaults follow the cited papers' usual settings)."""

    #: white_patch: per-channel percentile of usable pixels (100 = plain max-RGB).
    percentile: float = 99.0
    #: shades_of_grey / grey_edge Minkowski norm.
    p: float = 6.0
    #: grey_edge Gaussian scale in pixels (of the analysed, possibly decimated, image).
    sigma: float = 1.0
    #: Pixel statistics run on an integer-stride decimation down to about this many pixels.
    max_pixels: int = 1_000_000
    #: A pixel whose largest channel is at or below this fraction of full scale is too dark.
    dark_level: float = 0.02


@dataclass(frozen=True)
class IlluminantEstimate:
    """The estimated colour of the light (``illuminant``), or ``None`` when refused."""

    method: IlluminantMethod
    illuminant: FloatArray | None  # unit-length linear RGB
    n_pixels: int
    measurements: tuple[Measurement, ...]
    warnings: tuple[str, ...] = field(default=())
    accuracy: str = ACCURACY_NOTE

    @property
    def verdict(self) -> Verdict:
        """PASS: scene fits the assumption; FAIL: flagged; NOT_MEASURED: refused."""
        if self.illuminant is None:
            return Verdict.NOT_MEASURED
        return worst(*(m.verdict for m in self.measurements))

    @property
    def reliable(self) -> bool:
        return self.verdict is Verdict.PASS

    @property
    def chromaticity(self) -> FloatArray | None:
        """r, g, b summing to 1."""
        if self.illuminant is None:
            return None
        out: FloatArray = self.illuminant / self.illuminant.sum()
        return out

    def to_dict(self) -> dict[str, Any]:
        e = self.illuminant
        chrom = self.chromaticity
        return {
            "method": self.method.value,
            "verdict": self.verdict.value,
            "illuminant_rgb": None if e is None else np.round(e, 6).tolist(),
            "chromaticity_rgb": None if chrom is None else np.round(chrom, 6).tolist(),
            "n_pixels": self.n_pixels,
            "measurements": [m.to_dict() for m in self.measurements],
            "warnings": list(self.warnings),
            "accuracy": self.accuracy,
        }


# ----------------------------------------------------------------------------- input handling


@dataclass(frozen=True)
class LinearView:
    """Linear RGB of an image (possibly decimated) with masks, shared by the colour modules."""

    rgb: FloatArray  # (h, w, 3) linear RGB, float64
    clipped: BoolArray  # a channel at its maximum code value
    dark: BoolArray
    stride: int


def image_full_scale(image: npt.NDArray[Any]) -> int:
    """255 for uint8, 65535 for uint16; anything else is refused."""
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return 255
    if arr.dtype == np.uint16:
        return 65535
    raise InvalidImageError(f"expected uint8 or uint16 image, got {arr.dtype}")


def check_color_image(image: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Validate a uint8/uint16 BGR (or gray) image; gray is expanded to 3 channels."""
    arr = np.asarray(image)
    image_full_scale(arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise InvalidImageError(f"expected H x W x 3 (BGR) or H x W image, got shape {arr.shape}")
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise InvalidImageError(f"image too small for analysis: {arr.shape[:2]}")
    return arr


def decode_linear_rgb(bgr: npt.NDArray[Any]) -> FloatArray:
    """uint8 / uint16 BGR -> linear RGB in [0, 1] (IEC 61966-2-1 decoding)."""
    if bgr.dtype == np.uint8:
        return srgb_decode_u8(bgr[..., ::-1])
    full = image_full_scale(bgr)
    return srgb_decode(bgr[..., ::-1].astype(np.float64) / full)


def linear_view(image: npt.NDArray[Any], max_pixels: int, dark_level: float) -> LinearView:
    arr = check_color_image(image)
    h, w = arr.shape[:2]
    stride = max(1, math.ceil(math.sqrt(h * w / max_pixels))) if max_pixels > 0 else 1
    sub = arr[::stride, ::stride]
    full = image_full_scale(arr)
    clipped: BoolArray = np.asarray((sub >= full).any(axis=2), dtype=bool)
    dark: BoolArray = np.asarray(sub.max(axis=2) <= dark_level * full, dtype=bool)
    return LinearView(
        rgb=decode_linear_rgb(sub),
        clipped=clipped,
        dark=dark,
        stride=stride,
    )


def region_mask(shape: tuple[int, int], region: Region, stride: int) -> BoolArray:
    """A full-resolution region (mask or x, y, w, h) on the stride-decimated grid."""
    full = _mask(shape, region)
    out: BoolArray = full[::stride, ::stride]
    return out


# ----------------------------------------------------------------------------- statistics


def _chroma_spread(vectors: FloatArray) -> float | None:
    """RMS spread of rg chromaticity of non-negative RGB vectors (rows)."""
    s = vectors.sum(axis=1)
    ok = s > 1e-9
    if ok.sum() < 2:
        return None
    rg = vectors[ok, :2] / s[ok, None]
    return float(np.sqrt(rg.var(axis=0).sum()))


def _minkowski(values: FloatArray, p: float) -> FloatArray:
    # Scale by the max first so large p cannot overflow or underflow.
    top = values.max(axis=0)
    top = np.where(top > 0, top, 1.0)
    out: FloatArray = top * np.mean((values / top) ** p, axis=0) ** (1.0 / p)
    return out


def _unit(v: FloatArray) -> FloatArray | None:
    if not np.all(np.isfinite(v)) or float(np.min(v)) <= 1e-6 * max(float(np.max(v)), 1e-12):
        return None
    out: FloatArray = v / np.linalg.norm(v)
    return out


def estimate_illuminant(
    image: npt.NDArray[Any],
    method: IlluminantMethod | str = IlluminantMethod.GREY_WORLD,
    region: Region | None = None,
    params: IlluminantParams | None = None,
    thresholds: IlluminantThresholds | None = None,
) -> IlluminantEstimate:
    """Estimate the colour of the light from a uint8/uint16 BGR image, without a chart.

    ``region`` (a boolean mask or ``(x, y, width, height)`` in full-resolution pixels)
    restricts the statistics to part of the image. The result is labelled relative
    (``accuracy``); check ``verdict`` / ``reliable`` before using it.
    """
    m = IlluminantMethod(method)
    pr = params or IlluminantParams()
    t = thresholds or IlluminantThresholds()
    if not 0.0 < pr.percentile <= 100.0:
        raise InvalidParameterError("percentile must be in (0, 100]")
    if pr.p < 1.0:
        raise InvalidParameterError("Minkowski p must be >= 1")
    if pr.sigma <= 0:
        raise InvalidParameterError("sigma must be positive")
    arr = check_color_image(image)
    view = linear_view(arr, pr.max_pixels, pr.dark_level)
    inside = (
        np.ones(view.clipped.shape, dtype=bool)
        if region is None
        else region_mask((arr.shape[0], arr.shape[1]), region, view.stride)
    )
    n_inside = int(inside.sum())
    clipped_frac = float((view.clipped & inside).sum() / n_inside) if n_inside else None
    usable = inside & ~view.clipped & ~view.dark
    n_usable = int(usable.sum())
    warnings: list[str] = []
    meas: list[Measurement] = [
        Measurement("illuminant.clipped_fraction", clipped_frac, t.max_clipped_fraction)
    ]
    if view.stride > 1:
        warnings.append(f"statistics on every {view.stride}th pixel (max_pixels {pr.max_pixels})")
    if n_usable < t.min_pixels:
        warnings.append(f"refused: {n_usable} usable pixels, need {t.min_pixels}")
        return IlluminantEstimate(m, None, n_usable, tuple(meas), tuple(warnings))

    px = view.rgb[usable]
    raw: FloatArray
    spread_source: FloatArray = px
    if m is IlluminantMethod.GREY_WORLD:
        raw = px.mean(axis=0)
    elif m is IlluminantMethod.SHADES_OF_GREY:
        raw = _minkowski(px, pr.p)
    elif m is IlluminantMethod.WHITE_PATCH:
        raw = np.percentile(px, pr.percentile, axis=0)
    else:
        raw, spread_source, edge_frac, n_edge_px = _grey_edge(view, inside, usable, pr, t)
        meas.append(Measurement("illuminant.edge_fraction", edge_frac, t.min_edge_fraction, False))
        n_usable = n_edge_px
        if n_edge_px < t.min_pixels:
            warnings.append(f"refused: {n_edge_px} usable edge pixels, need {t.min_pixels}")
            return IlluminantEstimate(m, None, n_edge_px, tuple(meas), tuple(warnings))
    spread = _chroma_spread(spread_source)
    meas.append(Measurement("illuminant.chroma_spread", spread, t.min_chroma_spread, False))
    e = _unit(np.asarray(raw, dtype=np.float64))
    if e is None:
        warnings.append("refused: a channel of the estimate is zero (no light in that channel)")
        return IlluminantEstimate(m, None, n_usable, tuple(meas), tuple(warnings))
    for x in meas:
        if x.verdict is Verdict.FAIL:
            warnings.append(_FLAG_TEXT[x.name])
    return IlluminantEstimate(m, e, n_usable, tuple(meas), tuple(warnings))


_FLAG_TEXT = {
    "illuminant.chroma_spread": (
        "scene is close to a single colour: the estimate follows that colour, not the light"
    ),
    "illuminant.clipped_fraction": "many clipped pixels: bright surfaces lost their colour",
    "illuminant.edge_fraction": "too few edges for grey-edge",
}


def _grey_edge(
    view: LinearView,
    inside: BoolArray,
    usable: BoolArray,
    pr: IlluminantParams,
    t: IlluminantThresholds,
) -> tuple[FloatArray, FloatArray, float, int]:
    """First-order grey-edge: Minkowski norm of per-channel gradient magnitudes."""
    rgb = view.rgb.astype(np.float32)
    smooth = cv2.GaussianBlur(rgb, (0, 0), pr.sigma, borderType=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    mag = np.sqrt(gx.astype(np.float64) ** 2 + gy.astype(np.float64) ** 2)
    # Keep pixels whose smoothing support holds no clipped, dark or out-of-region pixel.
    radius = math.ceil(3.0 * pr.sigma) + 1
    bad = (~usable).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))
    clean = (cv2.dilate(bad, k) == 0) & inside
    # The image frame is excluded too: the reflected border has no real gradient there.
    clean[:radius, :] = clean[-radius:, :] = False
    clean[:, :radius] = clean[:, -radius:] = False
    vec = mag[clean]
    n_clean = int(clean.sum())
    if n_clean == 0:
        return np.zeros(3), np.zeros((0, 3)), 0.0, 0
    luma = vec @ np.array([0.2126, 0.7152, 0.0722])
    strong = luma > t.edge_level
    edge_frac = float(strong.mean())
    return _minkowski(vec, pr.p), vec[strong], edge_frac, int(strong.sum())


def estimate_all(
    image: npt.NDArray[Any],
    region: Region | None = None,
    params: IlluminantParams | None = None,
    thresholds: IlluminantThresholds | None = None,
) -> dict[IlluminantMethod, IlluminantEstimate]:
    """Every method on the same image (for comparing them; see ``method_spread_deg``)."""
    return {m: estimate_illuminant(image, m, region, params, thresholds) for m in IlluminantMethod}


def method_spread_deg(estimates: Sequence[IlluminantEstimate]) -> float | None:
    """Largest pairwise angular error between the non-refused estimates.

    A large spread means the methods disagree, i.e. at least one assumption is violated; a
    small spread is necessary, not sufficient, for a good estimate.
    """
    vs = [e.illuminant for e in estimates if e.illuminant is not None]
    if len(vs) < 2:
        return None
    return max(float(angular_error_deg(a, b)) for i, a in enumerate(vs) for b in vs[i + 1 :])


# ----------------------------------------------------------------------------- error metrics


def angular_error_deg(estimate: npt.ArrayLike, truth: npt.ArrayLike) -> FloatArray:
    """Recovery angular error in degrees: ``arccos(e . t / (|e| |t|))``.

    The standard colour-constancy error (used on the Gehler-Shi and NUS benchmarks):
    independent of the vectors' lengths. Works on (..., 3) arrays.
    """
    a = np.asarray(estimate, dtype=np.float64)
    b = np.asarray(truth, dtype=np.float64)
    cos = (a * b).sum(axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    out: FloatArray = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return out


def reproduction_angular_error_deg(estimate: npt.ArrayLike, truth: npt.ArrayLike) -> FloatArray:
    """Reproduction angular error (Finlayson and Zakizadeh 2014), degrees.

    Angle between ``truth / estimate`` (the colour a white surface takes after correcting
    with the estimate) and the achromatic vector (1, 1, 1).
    """
    a = np.asarray(estimate, dtype=np.float64)
    b = np.asarray(truth, dtype=np.float64)
    return angular_error_deg(b / a, np.ones_like(b))


def angular_error_stats(errors: npt.ArrayLike) -> dict[str, float]:
    """Summary used in colour-constancy tables: mean, median, trimean, best/worst 25 %, max.

    Trimean = (Q1 + 2 Q2 + Q3) / 4 (Tukey); best/worst 25 % = mean of the lowest/highest
    quarter (at least one value), as in Hordley and Finlayson 2006 / Gijsenij et al. 2011.
    """
    e = np.sort(np.asarray(errors, dtype=np.float64).ravel())
    if e.size == 0:
        raise InvalidParameterError("no errors given")
    q1, q2, q3 = (float(v) for v in np.percentile(e, [25, 50, 75]))
    k = max(1, round(e.size / 4))
    return {
        "n": float(e.size),
        "mean": float(e.mean()),
        "median": q2,
        "trimean": (q1 + 2.0 * q2 + q3) / 4.0,
        "best25": float(e[:k].mean()),
        "worst25": float(e[-k:].mean()),
        "max": float(e[-1]),
    }
