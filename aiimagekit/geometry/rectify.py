"""Perspective rectification: warp the plane into a fronto-parallel image."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage, FloatArray, as_bgr
from .homography import normalise


def plane_to_output(px_per_unit: float, origin: tuple[float, float] = (0.0, 0.0)) -> FloatArray:
    """Plane units -> output pixel *centres*: plane point (origin + (i+0.5)/s) is pixel i."""
    s = px_per_unit
    return np.array([[s, 0, -s * origin[0] - 0.5], [0, s, -s * origin[1] - 0.5], [0, 0, 1.0]])


def rectify_plane(
    image: npt.NDArray[np.uint8],
    plane_to_image: npt.ArrayLike,
    region: tuple[float, float, float, float],
    px_per_unit: float,
    max_side: int = 8192,
) -> BGRImage:
    """Fronto-parallel view of the plane rectangle ``region = (x0, y0, x1, y1)`` (plane units)."""
    bgr = as_bgr(image)
    x0, y0, x1, y1 = region
    if x1 <= x0 or y1 <= y0 or px_per_unit <= 0:
        raise InvalidParameterError("need x1 > x0, y1 > y0 and px_per_unit > 0")
    out_w, out_h = round((x1 - x0) * px_per_unit), round((y1 - y0) * px_per_unit)
    if max(out_w, out_h) > max_side or min(out_w, out_h) < 1:
        raise InvalidParameterError(f"output {out_w}x{out_h} outside 1..{max_side}")
    m = plane_to_output(px_per_unit, (x0, y0)) @ np.linalg.inv(np.asarray(plane_to_image, float))
    out: BGRImage = np.asarray(
        cv2.warpPerspective(
            bgr,
            normalise(m),
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        ),
        dtype=np.uint8,
    )
    return out


def rectify_quad(
    image: npt.NDArray[np.uint8], corners: npt.ArrayLike, width: int, height: int
) -> BGRImage:
    """Warp the quadrilateral (TL, TR, BR, BL image px) onto a ``width`` x ``height`` image."""
    if width < 1 or height < 1:
        raise InvalidParameterError("width and height must be >= 1")
    src = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    m = cv2.getPerspectiveTransform(src, dst)
    out: BGRImage = np.asarray(
        cv2.warpPerspective(as_bgr(image), m, (width, height), flags=cv2.INTER_LINEAR),
        dtype=np.uint8,
    )
    return out
