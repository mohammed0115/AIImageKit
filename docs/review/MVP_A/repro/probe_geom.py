"""Geometry probes: homography, markers, quadrilateral, rectification. Numpy and OpenCV are the oracles."""

from __future__ import annotations

import sys
import traceback

import cv2
import numpy as np

sys.path.insert(0, "/home/mohammed/AIImageKit-review")

import aiimagekit as aik
from aiimagekit.core.exceptions import DetectionError
from aiimagekit.geometry.homography import (
    apply_homography,
    fit_homography,
    local_scale,
    reprojection_errors,
)
from aiimagekit.geometry.markers import (
    MarkerLayout,
    detect_markers,
    estimate_plane_pose,
    render_marker,
)
from aiimagekit.geometry.quad import detect_quad
from aiimagekit.geometry.rectify import rectify_plane, rectify_quad


def show(key: str, value: object) -> None:
    print(f"{key} {value}", flush=True)


def main() -> None:
    show("FILE", aik.__file__)
    rng = np.random.default_rng(2)
    src = rng.uniform(0, 200, (12, 2))
    H = np.array([[1.15, 0.08, 12.0], [-0.04, 0.92, 7.0], [0.0004, -0.0002, 1.0]])
    dst = apply_homography(H, src)  # subject maps points; oracle below uses the same matrix product
    # independent map
    hom = np.hstack([src, np.ones((len(src), 1))]) @ H.T
    dst_oracle = hom[:, :2] / hom[:, 2:3]
    show("MAP_ERR", float(np.max(np.abs(dst - dst_oracle))))
    fit, mask = fit_homography(src, dst_oracle)
    err = reprojection_errors(fit, src, dst_oracle)
    show("FIT_RMS", float(np.sqrt(np.mean(err**2))))
    show("FIT_INLIERS", int(mask.sum()))
    bad = dst_oracle.copy()
    bad[0] += (40, -30)
    bad[1] += (-25, 35)
    fit_r, inl = fit_homography(src, bad, ransac_px=2.0)
    err_in = reprojection_errors(fit_r, src[inl], bad[inl])
    show("RANSAC", f"inliers={int(inl.sum())} outlier_flags={list(~inl)[:2]} rms={float(np.sqrt(np.mean(err_in**2))):.4f}")
    scale = np.array([[2.0, 0, 0], [0, 3.0, 0], [0, 0, 1.0]])
    show("SCALE", local_scale(scale, [[10.0, 20.0], [0.0, 0.0]]).tolist())
    line = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 1]], float)
    try:
        fit_homography(line, line + (0, 5))
        show("COLLINEAR", "NO_EXCEPTION")
    except DetectionError as exc:
        show("COLLINEAR", f"DetectionError {exc}")

    # four markers, known warp
    side = 70
    canvas = np.full((460, 520), 255, np.uint8)
    centres = {0: (90, 90), 1: (400, 100), 2: (80, 340), 3: (410, 350)}
    for mid, (cx, cy) in centres.items():
        glyph = render_marker(mid, side)
        x, y = cx - side // 2, cy - side // 2
        canvas[y : y + side, x : x + side] = glyph
    layout = MarkerLayout.from_centres(centres, side)
    warp = np.array([[0.95, 0.12, 18.0], [-0.06, 0.9, 16.0], [0.00025, 0.00015, 1.0]])
    view = cv2.warpPerspective(canvas, warp, (520, 460), flags=cv2.INTER_LINEAR, borderValue=255)
    bgr = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    found = detect_markers(bgr)
    show("MARKERS", [(m.marker_id, np.round(m.corners, 2).tolist()) for m in found])
    pose = estimate_plane_pose(found, layout)
    if pose is None:
        show("POSE", "NONE")
    else:
        plane = np.vstack([layout.corners[m.marker_id] for m in found if m.marker_id in layout.corners])
        pred = apply_homography(pose.plane_to_image, plane)
        truth = apply_homography(warp, plane)
        show(
            "POSE",
            f"ids={pose.marker_ids} rms={pose.rms_px:.4f} max={pose.max_px:.4f} "
            f"corner_err={float(np.max(np.linalg.norm(pred - truth, axis=1))):.4f}",
        )
        rect = rectify_plane(bgr, pose.plane_to_image, (40, 40, 200, 160), px_per_unit=1.0)
        show("RECT_POSE_SHAPE", rect.shape)
    # two markers on the left, error at the right-hand centre
    left = {i: centres[i] for i in (0, 2)}
    pose2 = estimate_plane_pose([m for m in found if m.marker_id in left], MarkerLayout.from_centres(left, side))
    if pose2 is None:
        show("TWO", "NONE")
    else:
        far = np.array([[centres[1][0], centres[1][1]]], float)
        pred = apply_homography(pose2.plane_to_image, far)
        truth = apply_homography(warp, far)
        show("TWO", f"far_err={float(np.linalg.norm(pred - truth)):.3f} rms={pose2.rms_px:.4f}")
    one = [m for m in found if m.marker_id == 0]
    pose1 = estimate_plane_pose(one, MarkerLayout.from_centres({0: centres[0]}, side), min_markers=1)
    show("ONE", "NONE" if pose1 is None else f"rms={pose1.rms_px:.4f} n={pose1.n_points}")
    flipped = cv2.flip(bgr, 1)
    try:
        show("MIRROR", [m.marker_id for m in detect_markers(flipped)])
    except Exception as exc:
        show("MIRROR", f"{type(exc).__name__} {exc}")

    # quadrilateral
    board = np.full((400, 420, 3), 255, np.uint8)
    x0, y0, x1, y1 = 60, 50, 340, 300
    board[y0:y1, x0:x1] = (20, 20, 20)
    quad = detect_quad(board)
    if quad is None:
        show("QUAD", "NONE")
    else:
        truth_c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        # corners are pixel centres of the object edge; allow 1.5 px
        err = np.max(np.linalg.norm(quad.corners - truth_c, axis=1))
        show("QUAD", f"err={err:.3f} corners={np.round(quad.corners, 2).tolist()} refined={quad.refined}")
    show("QUAD_BLANK", detect_quad(np.full((200, 200, 3), 128, np.uint8)) is None)
    # rectify a quad back to a known raster
    src_img = np.zeros((180, 220, 3), np.uint8)
    src_img[40:140, 50:170] = (0, 0, 200)
    corners = np.array([[50, 40], [169, 40], [169, 139], [50, 139]], np.float32)
    out = rectify_quad(src_img, corners, 120, 100)
    show("RECT_QUAD", f"shape={out.shape} centre={out[50, 60].tolist()} corner={out[0, 0].tolist()}")
    # output size of rectify_plane with an identity mapping
    ident = np.eye(3)
    plain = np.zeros((100, 120, 3), np.uint8)
    plain[20:60, 30:80] = (0, 180, 0)
    view = rectify_plane(plain, ident, (30, 20, 80, 60), px_per_unit=2.0)
    show("RECT_SIZE", f"shape={view.shape} expected_hw={(80, 100)}")
    try:
        rectify_plane(plain, ident, (0, 0, 1, 1), px_per_unit=100000)
        show("RECT_HUGE", "NO_EXCEPTION")
    except Exception as exc:
        show("RECT_HUGE", type(exc).__name__)
    show("DONE", "geom")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
