"""Exposure correction: automatic gamma, CLAHE on lightness, percentile contrast stretch.

All three work on 8-bit sRGB-encoded values and are deterministic. Before / after numbers
come from ``aiimagekit.quality.assess_exposure`` (Rec.601 luma).

* ``gamma_auto`` (default) - one power curve ``out = 255 * (in / 255) ** gamma`` applied to
  every channel through a lookup table. ``gamma`` is solved (bisection on the channel
  histograms) so that the mean luma lands on ``target_mean`` (default 118, the sRGB encoding
  of an 18 % grey); clamped to ``[min_gamma, max_gamma]`` = ``[0.25, 4.0]``. When the mean is
  already within ``tolerance`` (default 20 levels) of the target, the image is left unchanged.
  Black stays black and white stays white; saturation changes slightly with gamma.
* ``clahe`` - Contrast Limited Adaptive Histogram Equalisation (Zuiderveld, Graphics Gems IV,
  1994) on the L* channel of CIELAB only (OpenCV 8-bit Lab), so a* and b* are kept and hue
  barely moves. ``clip_limit`` (default 2.0) and ``tile_grid`` (default 8 x 8 tiles) are
  OpenCV's ``createCLAHE`` parameters. It raises local contrast everywhere, also in images
  that were well exposed: use it on purpose, not as an automatic fix.
* ``stretch`` - percentile contrast stretch of luma: the ``low_percentile`` (default 1) and
  ``high_percentile`` (default 99) luma levels are mapped to 0 and 255. Every pixel's B, G
  and R are multiplied by the same factor (new luma / old luma), so channel ratios, and with
  them hue, are kept; where that factor would push a channel past 255 it is lowered to fit.
  Images whose percentile range is under 2 levels are left unchanged.

The corrected image no longer shows how the scene was captured: judge exposure (and colour)
on the original image.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage, to_gray
from ._common import EnhanceResult, check_image, choice, integer, number, single


class ExposureMethod(StrEnum):
    GAMMA_AUTO = "gamma_auto"
    CLAHE = "clahe"
    STRETCH = "stretch"


#: Mean luma of the sRGB encoding of 18 % reflectance (mid grey).
DEFAULT_TARGET_MEAN = 118.0
_LEVELS = np.arange(256, dtype=np.float64)
_BISECT_STEPS = 60


def _gamma_lut(gamma: float) -> npt.NDArray[np.uint8]:
    lut: npt.NDArray[np.uint8] = np.clip(
        np.round(255.0 * (_LEVELS / 255.0) ** gamma), 0, 255
    ).astype(np.uint8)
    return lut


def _mean_after(hist: npt.NDArray[np.float64], gamma: float) -> float:
    return float(hist @ (255.0 * (_LEVELS / 255.0) ** gamma))


#: Rec.601 luma weights in B, G, R order (as ``cv2.COLOR_BGR2GRAY``).
_LUMA_BGR = (0.114, 0.587, 0.299)


def solve_gamma(image: npt.NDArray[np.uint8], target: float, lo: float, hi: float) -> float:
    """Gamma in ``[lo, hi]`` whose per-channel curve brings the mean luma closest to
    ``target``.

    ``image`` is uint8 BGR (or gray). The mean luma after the curve is computed exactly (up
    to rounding) from the three channel histograms; it falls monotonically with gamma, so a
    fixed number of bisection steps in log gamma is accurate and deterministic.
    """
    arr = np.asarray(image)
    planes = [arr] if arr.ndim == 2 else [arr[:, :, c] for c in range(3)]
    weights = (1.0,) if arr.ndim == 2 else _LUMA_BGR
    hist = np.zeros(256, dtype=np.float64)
    for w, plane in zip(weights, planes, strict=True):
        h = np.bincount(plane.ravel(), minlength=256).astype(np.float64)
        hist += w * h / h.sum()
    if _mean_after(hist, lo) <= target:
        return lo
    if _mean_after(hist, hi) >= target:
        return hi
    a, b = math.log(lo), math.log(hi)
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (a + b)
        if _mean_after(hist, math.exp(mid)) > target:
            a = mid
        else:
            b = mid
    return math.exp(0.5 * (a + b))


def _gamma_auto(
    src: BGRImage, target: float, tolerance: float, lo: float, hi: float
) -> tuple[BGRImage, dict[str, Any], bool, str]:
    gray = to_gray(src)
    mean = float(gray.mean(dtype=np.float64))
    params: dict[str, Any] = {
        "target_mean": target,
        "tolerance": tolerance,
        "min_gamma": lo,
        "max_gamma": hi,
    }
    if abs(mean - target) <= tolerance:
        params["gamma"] = 1.0
        return src.copy(), params, False, "mean luma already within tolerance of the target"
    g = solve_gamma(src, target, lo, hi)
    params["gamma"] = round(g, 6)
    note = "gamma clamped: target not reachable" if g in (lo, hi) else ""
    out: BGRImage = np.asarray(cv2.LUT(src, _gamma_lut(g)), dtype=np.uint8)
    return out, params, True, note


def _clahe(src: BGRImage, clip_limit: float, tile_grid: int) -> tuple[BGRImage, dict[str, Any]]:
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[:, :, 0] = clahe.apply(np.ascontiguousarray(lab[:, :, 0]))
    out: BGRImage = np.asarray(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), dtype=np.uint8)
    return out, {"clip_limit": clip_limit, "tile_grid": tile_grid, "channel": "L*"}


def _stretch(src: BGRImage, low: float, high: float) -> tuple[BGRImage, dict[str, Any], bool, str]:
    gray = to_gray(src)
    lo, hi = (float(v) for v in np.percentile(gray, [low, high]))
    params: dict[str, Any] = {
        "low_percentile": low,
        "high_percentile": high,
        "luma_low": lo,
        "luma_high": hi,
    }
    if hi - lo < 2.0:
        return src.copy(), params, False, "flat image: percentile range under 2 levels"
    y = gray.astype(np.float64)
    y_new = np.clip((y - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(y > 0, y_new / y, 0.0)
    peak = src.max(axis=2).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.minimum(k, np.where(peak > 0, 255.0 / peak, 0.0))
    out: BGRImage = np.clip(np.round(src.astype(np.float64) * k[:, :, None]), 0, 255).astype(
        np.uint8
    )
    return out, params, True, ""


def correct_exposure(
    image: npt.NDArray[Any],
    *,
    method: ExposureMethod | str = ExposureMethod.GAMMA_AUTO,
    target_mean: float = DEFAULT_TARGET_MEAN,
    tolerance: float = 20.0,
    min_gamma: float = 0.25,
    max_gamma: float = 4.0,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
) -> EnhanceResult:
    """Correct under- or over-exposure of a uint8 BGR (or gray) image.

    ``target_mean``, ``tolerance``, ``min_gamma`` and ``max_gamma`` apply to ``gamma_auto``;
    ``clip_limit`` and ``tile_grid`` to ``clahe``; ``low_percentile`` and ``high_percentile``
    to ``stretch`` (module docstring for each method). Returns a new image and a record with
    before / after exposure measurements; the input is never modified. Deterministic.

    For display or downstream use: judge exposure and measure colour on the original image.
    """
    src = check_image(image)
    m = ExposureMethod(choice("method", str(method), tuple(x.value for x in ExposureMethod)))
    applied, note = True, ""
    if m is ExposureMethod.GAMMA_AUTO:
        t = number("target_mean", target_mean, lo=1.0, hi=254.0)
        tol = number("tolerance", tolerance, lo=0.0, hi=127.0)
        lo = number("min_gamma", min_gamma, lo=0.0, hi=1.0, lo_open=True)
        hi = number("max_gamma", max_gamma, lo=1.0, hi=20.0)
        out, params, applied, note = _gamma_auto(src, t, tol, lo, hi)
    elif m is ExposureMethod.CLAHE:
        cl = number("clip_limit", clip_limit, lo=0.0, hi=100.0, lo_open=True)
        tg = integer("tile_grid", tile_grid, lo=1, hi=64)
        out, params = _clahe(src, cl, tg)
    else:
        lp = number("low_percentile", low_percentile, lo=0.0, hi=100.0)
        hp = number("high_percentile", high_percentile, lo=0.0, hi=100.0)
        if lp >= hp:
            raise InvalidParameterError("low_percentile must be below high_percentile")
        out, params, applied, note = _stretch(src, lp, hp)
    return single("exposure", m.value, params, src, out, applied=applied, note=note)
