"""Fiducial (ArUco) markers and plane pose from a known marker layout.

Detection uses OpenCV's ``cv2.aruco.ArucoDetector`` with sub-pixel corner refinement. A
``MarkerLayout`` says where each marker id sits on the plane (4 corners, TL TR BR BL, in plane
units); every detected corner of a known id becomes a point pair and the plane-to-image
homography is fitted to all of them (RANSAC first, then least squares on the inliers).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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


_REFINEMENT = {
    "none": cv2.aruco.CORNER_REFINE_NONE,
    "subpix": cv2.aruco.CORNER_REFINE_SUBPIX,
    "contour": cv2.aruco.CORNER_REFINE_CONTOUR,
    "apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,
}


@dataclass(frozen=True)
class MarkerDetectorSettings:
    """Parameters of OpenCV's ArUco detector (D-045).

    ``min_marker_distance_rate`` defaults to 0.08 instead of OpenCV's 0.125: in OpenCV 4.12
    and 4.13 that filter can drop a real marker next to a nearby candidate. On synthetic JPEG
    scenes (16 markers x 20 images, ``tests/test_marker_detection.py``) 0.08 gives the same
    counts on 4.10, 4.12 and 4.13 (40 px markers 320, 30 px 320, 24 px 317, 20 px 274),
    whereas 0.125 loses 2 of the 40 px markers on 4.12 / 4.13; 0.05 loses one 24 px marker
    and 0.025 produces duplicate ids. ``extra`` sets any other
    ``cv2.aruco.DetectorParameters`` attribute by name (for example
    ``{"adaptiveThreshConstant": 10}``); unknown names are refused.
    """

    min_marker_distance_rate: float = 0.08
    adaptive_thresh_constant: float = 7.0
    corner_refinement: str = "subpix"
    extra: Mapping[str, float | int | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.corner_refinement not in _REFINEMENT:
            raise InvalidParameterError(f"corner_refinement must be one of {sorted(_REFINEMENT)}")
        if not 0.0 <= self.min_marker_distance_rate < 1.0:
            raise InvalidParameterError("min_marker_distance_rate must be in [0, 1)")
        probe = cv2.aruco.DetectorParameters()
        for name in self.extra:
            if name.startswith("_") or not hasattr(probe, name):
                raise InvalidParameterError(f"unknown ArUco detector parameter {name!r}")

    def to_opencv(self) -> cv2.aruco.DetectorParameters:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = _REFINEMENT[self.corner_refinement]
        params.minMarkerDistanceRate = self.min_marker_distance_rate
        params.adaptiveThreshConstant = self.adaptive_thresh_constant
        for name, value in self.extra.items():
            try:
                setattr(params, name, value)
            except (TypeError, ValueError, cv2.error) as exc:
                raise InvalidParameterError(f"bad value for {name!r}: {exc}") from exc
        return params


def detect_markers(
    gray: npt.NDArray[np.uint8],
    dictionary: str = "4X4_50",
    settings: MarkerDetectorSettings | None = None,
) -> list[DetectedMarker]:
    """All markers of ``dictionary`` in a gray (or BGR) uint8 image, sorted by id.

    An id found more than once keeps its largest detection (D-045).
    """
    img: npt.NDArray[np.uint8] = np.asarray(gray, dtype=np.uint8)
    if img.ndim == 3:
        img = np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    params = (settings or MarkerDetectorSettings()).to_opencv()
    detector = cv2.aruco.ArucoDetector(marker_dictionary(dictionary), params)
    corners, ids, _ = detector.detectMarkers(img)
    if len(corners) == 0:  # OpenCV returns ids=None when nothing is found
        return []
    best: dict[int, tuple[float, DetectedMarker]] = {}
    for i, c in zip(np.asarray(ids).ravel(), corners, strict=True):
        pts = np.asarray(c, dtype=np.float64).reshape(4, 2)
        area = abs(float(cv2.contourArea(pts.astype(np.float32))))
        if int(i) not in best or area > best[int(i)][0]:
            best[int(i)] = (area, DetectedMarker(int(i), pts))
    return [best[k][1] for k in sorted(best)]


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
    rms_px: float  # over the inliers
    max_px: float  # over the inliers
    #: Reprojection error over every point, inliers and outliers (D-046).
    rms_all_px: float = 0.0
    max_all_px: float = 0.0
    #: Inlier threshold used (pixels).
    ransac_px: float = 0.0

    @property
    def inlier_fraction(self) -> float:
        return self.n_inliers / self.n_points if self.n_points else 0.0

    @property
    def minority_inliers(self) -> bool:
        """The pose rests on fewer than half of the detected corners (D-046)."""
        return 2 * self.n_inliers < self.n_points

    @property
    def inconsistent(self) -> bool:
        """Minority of inliers, or an RMS error over all corners above the inlier threshold:
        the corners do not fit one plane homography (lens distortion, bad detections)."""
        return self.minority_inliers or self.rms_all_px > self.ransac_px

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "markers",
            "plane_to_image": np.round(self.plane_to_image, 10).tolist(),
            "marker_ids": list(self.marker_ids),
            "n_points": self.n_points,
            "n_inliers": self.n_inliers,
            "reprojection_rms_px": round(self.rms_px, 4),
            "reprojection_max_px": round(self.max_px, 4),
            "reprojection_rms_all_px": round(self.rms_all_px, 4),
            "reprojection_max_all_px": round(self.max_all_px, 4),
            "inlier_fraction": round(self.inlier_fraction, 6),
            "ransac_px": round(self.ransac_px, 4),
        }


def estimate_plane_pose(
    found: list[DetectedMarker],
    layout: MarkerLayout,
    min_markers: int = 2,
    ransac_px: float | None = None,
    ransac_rel: float = 0.05,
) -> PlanePose | None:
    """Plane pose from detected markers of the layout; None with fewer than ``min_markers``.

    One marker (4 corners) determines a homography exactly but extrapolates badly away from
    it, so the default asks for two. The inlier threshold is ``ransac_px`` when given, else
    ``max(3, ransac_rel * median marker side in pixels)`` (D-046). When RANSAC keeps fewer
    than half of the corners, the least-squares fit on all corners is used instead if it
    keeps more corners within the threshold; ``PlanePose.minority_inliers`` flags a pose that
    still rests on a minority.
    """
    if min_markers < 1:
        raise InvalidParameterError("min_markers must be >= 1")
    if ransac_px is not None and not ransac_px > 0:
        raise InvalidParameterError("ransac_px must be > 0")
    if not 0.0 < ransac_rel < 1.0:
        raise InvalidParameterError("ransac_rel must be in (0, 1)")
    known = [m for m in found if m.marker_id in layout.corners]
    if len(known) < min_markers:
        return None
    plane = np.vstack([layout.corners[m.marker_id] for m in known])
    image = np.vstack([m.corners for m in known])
    if ransac_px is None:
        sides = [
            float(np.linalg.norm(m.corners[(k + 1) % 4] - m.corners[k]))
            for m in known
            for k in range(4)
        ]
        thr = max(3.0, ransac_rel * float(np.median(sides)))
    else:
        thr = float(ransac_px)
    if len(known) >= 2:
        _, inl = fit_homography(plane, image, thr)
        if inl.sum() < 4:
            return None
        # RANSAC's mask comes from a minimal 4-point model; re-classify every point against
        # the least-squares fit on its inliers, then refit (one refinement round).
        h0, _ = fit_homography(plane[inl], image[inl])
        err0 = reprojection_errors(h0, plane, image)
        if 2 * int(np.count_nonzero(err0 <= thr)) < len(plane):
            # A minority model can fit a few corners exactly and miss the rest by tens of
            # pixels (lens distortion); the plain least-squares fit spreads the error.
            h_all, _ = fit_homography(plane, image)
            err_all = reprojection_errors(h_all, plane, image)
            if np.count_nonzero(err_all <= thr) > np.count_nonzero(err0 <= thr):
                err0 = err_all
        inl = err0 <= thr
        if inl.sum() < 4:
            return None
    else:
        inl = np.ones(len(plane), dtype=bool)
    h, _ = fit_homography(plane[inl], image[inl])
    err = reprojection_errors(h, plane[inl], image[inl])
    err_all = reprojection_errors(h, plane, image)
    return PlanePose(
        plane_to_image=h,
        marker_ids=tuple(m.marker_id for m in known),
        n_points=len(plane),
        n_inliers=int(inl.sum()),
        rms_px=float(np.sqrt(np.mean(err**2))),
        max_px=float(np.max(err)),
        rms_all_px=float(np.sqrt(np.mean(err_all**2))),
        max_all_px=float(np.max(err_all)),
        ransac_px=thr,
    )
