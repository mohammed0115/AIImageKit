"""Fiducial (ArUco) markers and plane pose from a known marker layout.

Detection uses OpenCV's ``cv2.aruco.ArucoDetector`` with sub-pixel corner refinement. A
``MarkerLayout`` says where each marker id sits on the plane (4 corners, TL TR BR BL, in plane
units); every detected corner of a known id becomes a point pair and the plane-to-image
homography is fitted to all of them (RANSAC first, then least squares on the inliers).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import FloatArray, GrayImage
from .homography import fit_homography, reprojection_errors

_DICTIONARIES = {
    "4X4_50": cv2.aruco.DICT_4X4_50,
    "4X4_100": cv2.aruco.DICT_4X4_100,
    "5X5_100": cv2.aruco.DICT_5X5_100,
    "6X6_250": cv2.aruco.DICT_6X6_250,
    "ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
}


def marker_dictionary(name: str) -> cv2.aruco.Dictionary:
    if name not in _DICTIONARIES:
        raise InvalidParameterError(
            f"unknown dictionary {name!r}; use one of {sorted(_DICTIONARIES)}"
        )
    return cv2.aruco.getPredefinedDictionary(_DICTIONARIES[name])


def render_marker(marker_id: int, side_px: int, dictionary: str = "4X4_50") -> GrayImage:
    """The marker bitmap (black/white, no quiet zone) for printing or synthetic scenes."""
    img = cv2.aruco.generateImageMarker(marker_dictionary(dictionary), marker_id, side_px)
    out: GrayImage = np.asarray(img, dtype=np.uint8)
    return out


@dataclass(frozen=True)
class DetectedMarker:
    marker_id: int
    corners: FloatArray  # (4, 2) image px, TL TR BR BL

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.marker_id, "corners": np.round(self.corners, 3).tolist()}


def detect_markers(gray: npt.NDArray[np.uint8], dictionary: str = "4X4_50") -> list[DetectedMarker]:
    """All markers of ``dictionary`` in a gray (or BGR) uint8 image, sorted by id."""
    img: npt.NDArray[np.uint8] = np.asarray(gray, dtype=np.uint8)
    if img.ndim == 3:
        img = np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(marker_dictionary(dictionary), params)
    corners, ids, _ = detector.detectMarkers(img)
    if len(corners) == 0:  # OpenCV returns ids=None when nothing is found
        return []
    found = [
        DetectedMarker(int(i), np.asarray(c, dtype=np.float64).reshape(4, 2))
        for i, c in zip(np.asarray(ids).ravel(), corners, strict=True)
    ]
    found.sort(key=lambda m: m.marker_id)
    return found


@dataclass(frozen=True)
class MarkerLayout:
    """Marker id -> its 4 corners (TL, TR, BR, BL) in plane units."""

    corners: Mapping[int, FloatArray]
    dictionary: str = "4X4_50"

    @classmethod
    def from_centres(
        cls, centres: Mapping[int, tuple[float, float]], side: float, dictionary: str = "4X4_50"
    ) -> MarkerLayout:
        """Axis-aligned square markers of side ``side`` centred at ``centres``."""
        h = side / 2.0
        out = {
            int(i): np.array(
                [[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]], dtype=np.float64
            )
            for i, (x, y) in centres.items()
        }
        return cls(out, dictionary)


@dataclass(frozen=True)
class PlanePose:
    """Homography plane -> image estimated from markers, with its evidence."""

    plane_to_image: FloatArray
    marker_ids: tuple[int, ...]
    n_points: int
    n_inliers: int
    rms_px: float
    max_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "markers",
            "plane_to_image": np.round(self.plane_to_image, 10).tolist(),
            "marker_ids": list(self.marker_ids),
            "n_points": self.n_points,
            "n_inliers": self.n_inliers,
            "reprojection_rms_px": round(self.rms_px, 4),
            "reprojection_max_px": round(self.max_px, 4),
        }


def estimate_plane_pose(
    found: list[DetectedMarker],
    layout: MarkerLayout,
    min_markers: int = 2,
    ransac_px: float = 3.0,
) -> PlanePose | None:
    """Plane pose from detected markers of the layout; None with fewer than ``min_markers``.

    One marker (4 corners) determines a homography exactly but extrapolates badly away from
    it, so the default asks for two.
    """
    if min_markers < 1:
        raise InvalidParameterError("min_markers must be >= 1")
    known = [m for m in found if m.marker_id in layout.corners]
    if len(known) < min_markers:
        return None
    plane = np.vstack([layout.corners[m.marker_id] for m in known])
    image = np.vstack([m.corners for m in known])
    if len(known) >= 2:
        _, inl = fit_homography(plane, image, ransac_px)
        if inl.sum() < 4:
            return None
        # RANSAC's mask comes from a minimal 4-point model; re-classify every point against
        # the least-squares fit on its inliers, then refit (one refinement round).
        h0, _ = fit_homography(plane[inl], image[inl])
        inl = reprojection_errors(h0, plane, image) <= ransac_px
        if inl.sum() < 4:
            return None
    else:
        inl = np.ones(len(plane), dtype=bool)
    h, _ = fit_homography(plane[inl], image[inl])
    err = reprojection_errors(h, plane[inl], image[inl])
    return PlanePose(
        plane_to_image=h,
        marker_ids=tuple(m.marker_id for m in known),
        n_points=len(plane),
        n_inliers=int(inl.sum()),
        rms_px=float(np.sqrt(np.mean(err**2))),
        max_px=float(np.max(err)),
    )
