"""Denoising: non-local means, bilateral and Gaussian filters (OpenCV), deterministic.

Methods and what ``strength`` means for each:

* ``nl_means`` (default) - non-local means (Buades, Coll and Morel, CVPR 2005), OpenCV's
  ``fastNlMeansDenoisingColored``: averages pixels whose surrounding *patches* look alike, so
  repeated structure and edges survive while noise is averaged away. ``strength`` is the
  filter parameter ``h`` in grey levels (applied to luminance and, as ``h_color``, to colour).
  Default: ``h`` = the measured noise sigma (Immerkaer, edges excluded) clamped to
  ``[3, 20]``; patch 7 x 7, search window 21 x 21 (OpenCV's recommended values). Neutral
  images (B = G = R everywhere, e.g. expanded gray input) use the single-channel variant
  ``fastNlMeansDenoising`` and stay neutral.
* ``bilateral`` - bilateral filter (Tomasi and Manduchi, ICCV 1998): a Gaussian in space
  weighted by a Gaussian in colour difference, so it smooths flat areas and keeps strong
  edges. ``strength`` is the colour sigma in grey levels; default 3 x the measured noise
  sigma clamped to ``[10, 75]``. Spatial sigma ``sigma_space`` = 3 px.
* ``gaussian`` - Gaussian blur. ``strength`` is the spatial sigma in pixels (default 1.0).
  Not edge-preserving: it removes noise and fine detail alike.

Every denoiser removes some real detail along with the noise, and a denoised image can look
sharper than the capture was. Judge blur and noise on the original image (``assess_quality``
or ``analyze`` before enhancing), never on the denoised one.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage, to_gray
from ..quality.noise import immerkaer_sigma
from ._common import EnhanceResult, check_image, choice, integer, number, single


class DenoiseMethod(StrEnum):
    NL_MEANS = "nl_means"
    BILATERAL = "bilateral"
    GAUSSIAN = "gaussian"


#: Auto-strength clamps (grey levels), see the module docstring.
NL_MEANS_H_RANGE = (3.0, 20.0)
BILATERAL_SIGMA_RANGE = (10.0, 75.0)
GAUSSIAN_SIGMA_DEFAULT = 1.0


def _is_neutral(bgr: BGRImage) -> bool:
    """Every pixel has B == G == R (gray input expanded to BGR, or a neutral image)."""
    return bool(
        np.array_equal(bgr[:, :, 0], bgr[:, :, 1]) and np.array_equal(bgr[:, :, 1], bgr[:, :, 2])
    )


def _auto_sigma(bgr: BGRImage) -> float:
    return immerkaer_sigma(to_gray(bgr), exclude_edges=True)


def denoise(
    image: npt.NDArray[Any],
    *,
    method: DenoiseMethod | str = DenoiseMethod.NL_MEANS,
    strength: float | None = None,
    template_window: int = 7,
    search_window: int = 21,
    sigma_space: float = 3.0,
) -> EnhanceResult:
    """Reduce noise in a uint8 BGR (or gray) image; returns a new image and a record.

    ``strength=None`` picks the documented default for ``method`` (module docstring);
    ``template_window`` / ``search_window`` (odd, pixels) apply to ``nl_means`` only,
    ``sigma_space`` (pixels) to ``bilateral`` only. Gray input is expanded to 3 channels,
    like everywhere in the library. Same input and parameters give a byte-identical output.

    For display or downstream use: denoising hides noise *and* blur, so measure noise, blur
    and colour on the original image.
    """
    src = check_image(image)
    m = DenoiseMethod(choice("method", str(method), tuple(x.value for x in DenoiseMethod)))
    s = None if strength is None else number("strength", strength, lo=0.0, hi=255.0, lo_open=True)
    if m is DenoiseMethod.NL_MEANS:
        tw = integer("template_window", template_window, lo=3, hi=21, odd=True)
        sw = integer("search_window", search_window, lo=3, hi=51, odd=True)
        if sw < tw:
            raise InvalidParameterError("search_window must be >= template_window")
        h = s if s is not None else float(np.clip(_auto_sigma(src), *NL_MEANS_H_RANGE))
        if _is_neutral(src):
            # Gray content: the colour variant would pass through Lab and tint it slightly.
            one = cv2.fastNlMeansDenoising(np.ascontiguousarray(src[:, :, 0]), None, h, tw, sw)
            out = np.repeat(one[:, :, None], 3, axis=2)
        else:
            out = cv2.fastNlMeansDenoisingColored(src, None, h, h, tw, sw)
        params: dict[str, Any] = {
            "h": round(h, 6),
            "h_color": round(h, 6),
            "template_window": tw,
            "search_window": sw,
            "strength_source": "given" if s is not None else "auto",
        }
    elif m is DenoiseMethod.BILATERAL:
        ss = number("sigma_space", sigma_space, lo=0.0, hi=50.0, lo_open=True)
        sc = s if s is not None else float(np.clip(3.0 * _auto_sigma(src), *BILATERAL_SIGMA_RANGE))
        out = cv2.bilateralFilter(src, 0, sc, ss)
        params = {
            "sigma_color": round(sc, 6),
            "sigma_space": ss,
            "strength_source": "given" if s is not None else "auto",
        }
    else:
        sg = s if s is not None else GAUSSIAN_SIGMA_DEFAULT
        if sg > 50.0:
            raise InvalidParameterError("gaussian strength (sigma, px) must be <= 50")
        out = cv2.GaussianBlur(src, (0, 0), sg, sigmaY=sg, borderType=cv2.BORDER_REFLECT_101)
        params = {"sigma": sg, "strength_source": "given" if s is not None else "default"}
    result: BGRImage = np.ascontiguousarray(out, dtype=np.uint8)
    return single("denoise", m.value, params, src, result)
