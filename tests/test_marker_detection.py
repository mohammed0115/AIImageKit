"""ArUco detection on JPEG-compressed synthetic scenes across OpenCV builds (D-045).

Oracle: 16 markers of known id drawn with their quiet zone, seen in a random perspective,
blurred, noised, lit unevenly and JPEG-compressed. CI runs this on the OpenCV floor (4.12)
and on the newest allowed build (4.13).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from aiimagekit.core import InvalidParameterError
from aiimagekit.geometry import MarkerDetectorSettings, detect_markers, render_marker

IDS = range(16)


def _scene(seed: int, side: int = 40, quality: int = 70) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = 1200, 900
    canvas = np.full((h, w), 170, np.uint8)
    for k in IDS:
        x, y = 100 + (k % 4) * 260, 80 + (k // 4) * 200
        canvas[y - 12 : y + side + 12, x - 12 : x + side + 12] = 255
        canvas[y : y + side, x : x + side] = render_marker(k, side)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-80, 80, (4, 2)).astype(np.float32)
    img = cv2.warpPerspective(
        canvas, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=170
    )
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = np.clip(img + rng.normal(0, 3.0, img.shape), 0, 255)
    img = np.clip(img * (0.55 + 0.45 * np.arange(w) / w)[None, :], 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return np.asarray(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE), dtype=np.uint8)


@pytest.mark.parametrize(
    ("side", "quality", "expected"), [(40, 70, 320), (30, 60, 320), (24, 70, 317)]
)
def test_jpeg_scenes_detect_markers_without_duplicates(
    side: int, quality: int, expected: int
) -> None:
    found_total = 0
    for seed in range(20):
        found = detect_markers(_scene(seed, side, quality))
        ids = [m.marker_id for m in found]
        assert len(ids) == len(set(ids))  # one detection per id
        assert set(ids) <= set(IDS)
        found_total += len(ids)
    # Same count measured on OpenCV 4.10, 4.12 and 4.13 (x86_64 Linux) with the default
    # settings; macOS arm64 wheels found one marker fewer at 30 px (JPEG decoder rounding).
    assert found_total >= expected - 1


def test_default_beats_or_equals_opencv_default_filter() -> None:
    opencv_default = MarkerDetectorSettings(min_marker_distance_rate=0.125)
    ours = sum(len(detect_markers(_scene(s))) for s in range(20))
    theirs = sum(len(detect_markers(_scene(s), settings=opencv_default)) for s in range(20))
    assert ours >= theirs
    assert ours == 320


def test_settings_reach_opencv_and_are_validated() -> None:
    s = MarkerDetectorSettings(adaptive_thresh_constant=10, extra={"adaptiveThreshWinSizeStep": 4})
    p = s.to_opencv()
    assert p.adaptiveThreshConstant == 10
    assert p.adaptiveThreshWinSizeStep == 4
    assert p.minMarkerDistanceRate == pytest.approx(0.08)
    assert p.cornerRefinementMethod == cv2.aruco.CORNER_REFINE_SUBPIX
    assert len(detect_markers(_scene(0), settings=s)) >= 15
    with pytest.raises(InvalidParameterError):
        MarkerDetectorSettings(extra={"noSuchParameter": 1})
    with pytest.raises(InvalidParameterError):
        MarkerDetectorSettings(corner_refinement="magic")
    with pytest.raises(InvalidParameterError):
        MarkerDetectorSettings(min_marker_distance_rate=1.5)
