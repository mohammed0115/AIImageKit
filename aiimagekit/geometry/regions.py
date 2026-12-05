"""Regions given in plane coordinates (the marker layout's units), mapped into the image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import BoolArray
from .homography import apply_homography


@dataclass(frozen=True)
class PlaneRegion:
    """A polygon in plane units (the units of ``MarkerLayout``), at least 3 vertices.

    ``analyze`` maps it into the image through the plane pose found from the markers
    (D-047); without a pose it cannot be placed.
    """

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.all(np.isfinite(pts)):
            raise InvalidParameterError("a plane region needs >= 3 finite (x, y) points")

    @classmethod
    def rect(cls, x: float, y: float, width: float, height: float) -> PlaneRegion:
        """Axis-aligned rectangle in plane units (like the image ``(x, y, w, h)`` regions)."""
        if not (width > 0 and height > 0):
            raise InvalidParameterError("plane region width and height must be positive")
        return cls(((x, y), (x + width, y), (x + width, y + height), (x, y + height)))

    def image_points(self, plane_to_image: npt.ArrayLike) -> npt.NDArray[np.float64]:
        out: npt.NDArray[np.float64] = apply_homography(plane_to_image, self.points)
        return out

    def to_image_mask(self, plane_to_image: npt.ArrayLike, shape: tuple[int, int]) -> BoolArray:
        """Boolean mask of ``shape`` (height, width) covered by the mapped polygon."""
        canvas = np.zeros(shape, dtype=np.uint8)
        pts = self.image_points(plane_to_image)
        if not np.all(np.isfinite(pts)):  # behind the camera / at infinity: not placeable
            return canvas.astype(bool)
        poly = np.round(pts * 16).astype(np.int32)
        cv2.fillPoly(canvas, [poly], 1, lineType=cv2.LINE_8, shift=4)
        out: BoolArray = canvas.astype(bool)
        return out
