"""Geometry. Oracle: scenes rendered through an exactly known plane->image homography."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import aiimagekit as aik
from aiimagekit.core import InvalidParameterError
from aiimagekit.geometry import (
    DetectedMarker,
    apply_homography,
    camera_homography,
    detect_markers,
    detect_quad,
    estimate_plane_pose,
    fit_homography,
    local_scale,
    order_corners,
    rectify_plane,
    rectify_quad,
)

from .synth import (
    CANVAS_S,
    MARKER_CENTRES,
    PLANE_H,
    PLANE_W,
    marker_layout,
    reference_chart,
    render_plane,
    view_plane,
)

GRID = np.array([[x, y] for x in np.linspace(0, PLANE_W, 7) for y in np.linspace(0, PLANE_H, 5)])


def test_local_scale_of_a_fronto_parallel_camera_is_f_over_z() -> None:
    h = camera_homography(900.0, (480, 360), (0, 0, 0), (0, 0, 300.0))
    np.testing.assert_allclose(local_scale(h, GRID), 3.0, rtol=1e-12)
    np.testing.assert_allclose(apply_homography(h, [[0, 0]]), [[480, 360]])


def test_tilt_makes_scale_vary() -> None:
    h = camera_homography(900.0, (480, 360), (20, 0, 0), (0, 0, 300.0))
    s = local_scale(h, [[0, -60], [0, 60]])
    assert abs(s[0] - s[1]) / s.mean() > 0.1


def test_fit_homography_recovers_a_known_map_exactly() -> None:
    h = camera_homography(800.0, (400, 300), (10, -5, 3), (5.0, -2.0, 250.0))
    src = GRID - [120, 90]
    est, inl = fit_homography(src, apply_homography(h, src))
    assert inl.all()
    # OpenCV solves in float precision: ~1e-5 px, far below detection noise.
    np.testing.assert_allclose(apply_homography(est, src), apply_homography(h, src), atol=1e-4)


def test_fit_homography_ransac_rejects_outliers() -> None:
    h = camera_homography(800.0, (400, 300), (10, -5, 3), (0.0, 0.0, 250.0))
    src = GRID - [120, 90]
    dst = apply_homography(h, src)
    dst[[3, 11, 20]] += [[40, -25], [-30, 30], [55, 10]]
    est, inl = fit_homography(src, dst, ransac_px=2.0)
    assert not inl[[3, 11, 20]].any()
    assert inl.sum() == len(src) - 3
    good = np.ones(len(src), bool)
    good[[3, 11, 20]] = False
    np.testing.assert_allclose(apply_homography(est, src[good]), dst[good], atol=1e-4)


def test_fit_homography_needs_four_points() -> None:
    with pytest.raises(InvalidParameterError):
        fit_homography(GRID[:3], GRID[:3])


@pytest.mark.parametrize("rvec", [(0.0, 0.0, 0.0), (12.0, -8.0, 4.0), (-20.0, 15.0, -30.0)])
def test_markers_give_the_true_plane_pose_to_subpixel(rvec: tuple[float, float, float]) -> None:
    v = view_plane(render_plane(), rvec_deg=rvec, distance=400.0)  # whole plane in frame
    found = detect_markers(v.frame)
    assert [m.marker_id for m in found] == sorted(MARKER_CENTRES)
    pose = estimate_plane_pose(found, marker_layout())
    assert pose is not None
    assert pose.n_inliers == 4 * len(MARKER_CENTRES)
    err = np.linalg.norm(
        apply_homography(pose.plane_to_image, GRID) - apply_homography(v.plane_to_frame, GRID),
        axis=1,
    )
    assert err.max() < 0.5, err.max()
    assert pose.rms_px < 0.5


def test_pose_with_some_markers_hidden() -> None:
    v = view_plane(render_plane())
    frame = v.frame.copy()
    for mid in (0, 1, 3, 4):  # hide four of six markers
        c = apply_homography(v.plane_to_frame, [MARKER_CENTRES[mid]])[0]
        cv2.circle(frame, (round(c[0]), round(c[1])), 70, (150, 150, 150), -1)
    found = detect_markers(frame)
    assert {m.marker_id for m in found} == {2, 5}
    pose = estimate_plane_pose(found, marker_layout())
    assert pose is not None
    err = np.linalg.norm(
        apply_homography(pose.plane_to_image, GRID) - apply_homography(v.plane_to_frame, GRID),
        axis=1,
    )
    # Two markers on one side: the far side is extrapolated (measured ~2.1 px). Documented in
    # docs/limitations.md; callers get the evidence via PlanePose.marker_ids.
    assert err.max() < 3.0


def test_too_few_markers_gives_no_pose() -> None:
    v = view_plane(render_plane())
    found = detect_markers(v.frame)
    assert estimate_plane_pose(found[:1], marker_layout()) is None
    assert estimate_plane_pose(found[:1], marker_layout(), min_markers=1) is not None
    assert detect_markers(np.full((200, 200), 128, np.uint8)) == []


def test_rectification_restores_the_plane() -> None:
    canvas = render_plane(reference_chart())
    v = view_plane(canvas, rvec_deg=(15.0, -10.0, 6.0))
    pose = estimate_plane_pose(detect_markers(v.frame), marker_layout())
    assert pose is not None
    flat = rectify_plane(v.frame, pose.plane_to_image, (0, 0, PLANE_W, PLANE_H), CANVAS_S)
    assert flat.shape == canvas.shape
    inner = (slice(40, -40), slice(40, -40))
    diff = np.abs(flat[inner].astype(int) - canvas[inner].astype(int))
    assert np.median(diff) <= 1.0
    # mean is dominated by resampling blur at the marker / patch edges
    assert diff.mean() < 6.0


def _supersampled_quad(corners: np.ndarray, size: tuple[int, int], k: int = 8) -> np.ndarray:
    """Anti-aliased quad: corners (px-centre convention) drawn at k x, area-downsampled."""
    big = np.full((size[1] * k, size[0] * k, 3), 50, np.uint8)
    pts = np.round((corners + 0.5) * k - 0.5).astype(np.int32)
    cv2.fillConvexPoly(big, pts, (215, 220, 225))
    out: np.ndarray = cv2.resize(big, size, interpolation=cv2.INTER_AREA)
    return out


@pytest.mark.parametrize(
    "corners",
    [
        [[120.3, 90.7], [810.2, 130.1], [760.6, 600.4], [150.9, 560.2]],
        [[300.0, 80.0], [700.0, 200.0], [600.0, 650.0], [180.0, 500.0]],
    ],
)
def test_quad_corners_to_subpixel(corners: list[list[float]]) -> None:
    truth = np.array(corners)
    det = detect_quad(_supersampled_quad(truth, (960, 720)))
    assert det is not None
    assert det.refined
    assert np.abs(det.corners - truth).max() < 0.6, det.corners - truth


def test_no_quad_in_a_flat_image() -> None:
    assert detect_quad(np.full((300, 400, 3), 90, np.uint8)) is None


def test_order_corners_any_input_order() -> None:
    q = np.array([[10, 10], [100, 12], [98, 80], [12, 78]], float)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        np.testing.assert_array_equal(order_corners(q[perm]), q)


def test_rectify_quad_output_size() -> None:
    truth = np.array([[120.0, 90.0], [810.0, 130.0], [760.0, 600.0], [150.0, 560.0]])
    out = rectify_quad(_supersampled_quad(truth, (960, 720)), truth, 300, 200)
    assert out.shape == (200, 300, 3)
    assert out[20:-20, 20:-20].mean() > 200  # only the bright quad remains


def test_rectify_rejects_bad_regions() -> None:
    img = np.zeros((50, 50, 3), np.uint8)
    with pytest.raises(InvalidParameterError):
        rectify_plane(img, np.eye(3), (10, 10, 5, 20), 1.0)


def _barrel(img: np.ndarray, k: float) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    cx, cy = w / 2, h / 2
    dx, dy = xx - cx, yy - cy
    r2 = (dx * dx + dy * dy) / (max(w, h) / 2) ** 2
    mx = (cx + dx * (1 + k * r2)).astype(np.float32)
    my = (cy + dy * (1 + k * r2)).astype(np.float32)
    return np.asarray(
        cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=(150, 150, 150)), dtype=np.uint8
    )


def test_pose_threshold_is_relative_to_marker_size() -> None:
    found = detect_markers(view_plane(render_plane()).frame)
    pose = estimate_plane_pose(found, marker_layout())
    assert pose is not None
    sides = [np.linalg.norm(m.corners[1] - m.corners[0]) for m in found]
    assert pose.ransac_px == pytest.approx(max(3.0, 0.05 * float(np.median(sides))), rel=0.05)
    assert pose.ransac_px > 3.0
    assert not pose.inconsistent
    assert pose.to_dict()["inlier_fraction"] == 1.0
    fixed = estimate_plane_pose(found, marker_layout(), ransac_px=3.0)
    assert fixed is not None
    assert fixed.ransac_px == 3.0
    with pytest.raises(InvalidParameterError):
        estimate_plane_pose(found, marker_layout(), ransac_px=0.0)
    with pytest.raises(InvalidParameterError):
        estimate_plane_pose(found, marker_layout(), ransac_rel=1.5)


def test_minority_pose_is_flagged_and_all_corner_error_reported() -> None:
    """Downstream report (D-046): 6 of 16 corners, 28.7 px off elsewhere, passed silently."""
    found = detect_markers(view_plane(render_plane()).frame)
    rng = np.random.default_rng(3)
    spoiled = [
        DetectedMarker(m.marker_id, m.corners + (0 if i < 2 else rng.uniform(-60, 60, (4, 2))))
        for i, m in enumerate(found)
    ]
    pose = estimate_plane_pose(spoiled, marker_layout())
    assert pose is not None
    assert pose.minority_inliers
    assert pose.inconsistent
    assert pose.max_all_px > 10 * pose.max_px


def test_lens_distortion_gives_a_pose_inconsistent_warning() -> None:
    img = view_plane(render_plane()).frame
    cfg = aik.AnalysisConfig(marker_layout=marker_layout())
    clean = aik.analyze(img, cfg)
    assert "geometry.pose_inconsistent" not in {f.code for f in clean.findings}
    bent = aik.analyze(_barrel(img, 0.2), cfg)
    codes = {f.code: f.severity.value for f in bent.findings}
    assert codes.get("geometry.pose_inconsistent") == "warning"
    pose = bent.to_dict()["geometry"]["plane_pose"]
    assert pose["reprojection_rms_all_px"] > pose["ransac_px"]
