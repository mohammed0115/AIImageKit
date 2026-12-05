"""Perspective / geometry: homographies, ArUco markers, quadrilateral detection, rectification."""

from .homography import (
    apply_homography,
    camera_homography,
    fit_homography,
    local_scale,
    normalise,
    reprojection_errors,
)
from .markers import (
    DetectedMarker,
    MarkerDetectorSettings,
    MarkerLayout,
    PlanePose,
    detect_markers,
    estimate_plane_pose,
    marker_dictionary,
    render_marker,
)
from .quad import QuadDetection, detect_quad, order_corners
from .rectify import plane_to_output, rectify_plane, rectify_quad
from .regions import PlaneRegion

__all__ = [
    "DetectedMarker",
    "MarkerDetectorSettings",
    "MarkerLayout",
    "PlanePose",
    "PlaneRegion",
    "QuadDetection",
    "apply_homography",
    "camera_homography",
    "detect_markers",
    "detect_quad",
    "estimate_plane_pose",
    "fit_homography",
    "local_scale",
    "marker_dictionary",
    "normalise",
    "order_corners",
    "plane_to_output",
    "rectify_plane",
    "rectify_quad",
    "render_marker",
    "reprojection_errors",
]
