"""Helpers shared by the quality checks."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage


def downscale(bgr: BGRImage, max_side: int) -> tuple[BGRImage, float]:
    """Shrink so the long side is at most ``max_side`` (area interpolation). Returns scale."""
    if max_side < 16:
        raise InvalidParameterError("max_side must be at least 16")
    long_side = max(bgr.shape[:2])
    if long_side <= max_side:
        return bgr, 1.0
    s = max_side / long_side
    out: BGRImage = np.asarray(
        cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
    return out, s


def centre_crop(arr: npt.NDArray[Any], max_side: int) -> npt.NDArray[Any]:
    h, w = arr.shape[:2]
    ch, cw = min(h, max_side), min(w, max_side)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return arr[y0 : y0 + ch, x0 : x0 + cw]
