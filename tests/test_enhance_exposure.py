"""Exposure correction (aiimagekit.enhance.correct_exposure) on synthetic images."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from aiimagekit.core import InvalidImageError, InvalidParameterError
from aiimagekit.enhance import (
    DEFAULT_TARGET_MEAN,
    ExposureMethod,
    correct_exposure,
    solve_gamma,
)
from aiimagekit.quality import assess_exposure

from .synth import detailed_bgr

METHODS = [m.value for m in ExposureMethod]
PATCH = (slice(80, 112), slice(80, 112))  # inside the coloured patch


def _scene(gain: float, size: int = 256) -> np.ndarray:
    """Tinted fine texture with a flat coloured patch; ``gain`` scales every value."""
    base = detailed_bgr(0, size).astype(np.float64) * np.array([0.7, 1.0, 1.2])
    base[64:128, 64:128] = (40.0, 120.0, 200.0)
    return np.clip(np.round(base * gain), 0, 255).astype(np.uint8)


def _full_range(size: int = 256) -> np.ndarray:
    """Coloured image already spanning 0-255 in luma, mean near the target."""
    ramp = np.tile(np.linspace(0, 255, size), (size, 1))
    out = np.stack([ramp, ramp, ramp], axis=2)
    out[64:128, 64:128] = (60.0, 110.0, 170.0)
    return np.round(out).astype(np.uint8)


def _hue_deg(bgr: np.ndarray) -> float:
    lab = cv2.cvtColor(bgr[PATCH].astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    a, b = lab.reshape(-1, 3).mean(axis=0)[1:]
    return float(np.degrees(np.arctan2(b, a)))


def _hue_diff(h0: float, h1: float) -> float:
    return abs((h1 - h0 + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("gain", [0.25, 1.0, 1.6])
def test_deterministic_untouched_and_same_shape(method: str, gain: float) -> None:
    img = _scene(gain, 96)
    keep = img.copy()
    a = correct_exposure(img, method=method)
    b = correct_exposure(img.copy(), method=method)
    assert a.image.tobytes() == b.image.tobytes()
    assert a.to_dict() == b.to_dict()
    assert np.array_equal(img, keep)
    assert not np.shares_memory(a.image, img)
    assert a.image.dtype == np.uint8
    assert a.image.shape == img.shape
    json.dumps(a.to_dict())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("gain", [0.2, 0.35])
def test_under_exposed_mean_moves_up_toward_target(method: str, gain: float) -> None:
    r = correct_exposure(_scene(gain), method=method)
    assert r.before.mean_luma < DEFAULT_TARGET_MEAN
    assert r.after.mean_luma > r.before.mean_luma + 10.0
    assert abs(r.after.mean_luma - DEFAULT_TARGET_MEAN) < abs(
        r.before.mean_luma - DEFAULT_TARGET_MEAN
    )
    assert r.after.mean_luma == pytest.approx(assess_exposure(r.image).mean_luma)


@pytest.mark.parametrize("method", METHODS)
def test_over_exposed_mean_moves_down_toward_target(method: str) -> None:
    r = correct_exposure(_scene(1.6), method=method)
    assert r.before.mean_luma > 170.0
    assert r.after.mean_luma < r.before.mean_luma - 3.0
    assert r.after.mean_luma > DEFAULT_TARGET_MEAN - 30.0


@pytest.mark.parametrize("gain", [0.2, 0.35, 1.6])
def test_gamma_auto_lands_on_target(gain: float) -> None:
    r = correct_exposure(_scene(gain))
    (step,) = r.steps
    if step.params["gamma"] in (0.25, 4.0):
        assert step.note.startswith("gamma clamped")
    else:
        assert r.after.mean_luma == pytest.approx(DEFAULT_TARGET_MEAN, abs=3.0)


def test_gamma_auto_custom_target() -> None:
    r = correct_exposure(_scene(0.35), target_mean=90.0, tolerance=1.0)
    assert r.after.mean_luma == pytest.approx(90.0, abs=3.0)
    assert r.params["exposure"]["target_mean"] == 90.0


def test_well_exposed_image_is_left_alone_by_gamma_auto() -> None:
    img = _scene(1.0)
    r = correct_exposure(img)
    assert abs(r.before.mean_luma - DEFAULT_TARGET_MEAN) <= 20.0
    assert not r.applied
    assert r.steps[0].params["gamma"] == 1.0
    assert r.steps[0].note
    assert np.array_equal(r.image, img)
    assert r.image is not img


def test_full_range_image_changes_little_under_stretch() -> None:
    img = _full_range()
    r = correct_exposure(img, method="stretch")
    assert np.abs(r.image.astype(int) - img.astype(int)).mean() < 3.0
    assert r.after.mean_luma == pytest.approx(r.before.mean_luma, abs=3.0)


def test_well_exposed_image_keeps_its_mean_under_clahe() -> None:
    r = correct_exposure(_scene(1.0), method="clahe")
    assert r.after.mean_luma == pytest.approx(r.before.mean_luma, abs=5.0)


@pytest.mark.parametrize("method", ["clahe", "stretch"])
@pytest.mark.parametrize("gain", [0.35, 0.6, 1.0])
def test_hue_is_preserved(method: str, gain: float) -> None:
    img = _scene(gain)
    r = correct_exposure(img, method=method)
    limit = 2.0 if method == "stretch" else 5.0  # 8-bit rounding of dark values
    assert _hue_diff(_hue_deg(img), _hue_deg(r.image)) <= limit


def test_stretch_keeps_channel_ratios() -> None:
    img = _scene(0.35)
    r = correct_exposure(img, method="stretch")
    p0 = img[PATCH].reshape(-1, 3).astype(np.float64).mean(axis=0)
    p1 = r.image[PATCH].reshape(-1, 3).astype(np.float64).mean(axis=0)
    np.testing.assert_allclose(p1 / p1.sum(), p0 / p0.sum(), atol=0.01)
    assert r.steps[0].params["low_percentile"] == 1.0
    assert r.steps[0].params["high_percentile"] == 99.0


def test_flat_image_is_left_alone_by_stretch() -> None:
    img = np.full((32, 32, 3), 40, np.uint8)
    r = correct_exposure(img, method="stretch")
    assert not r.applied
    assert np.array_equal(r.image, img)


def test_clahe_parameters_are_recorded_and_used() -> None:
    img = _scene(0.35)
    a = correct_exposure(img, method="clahe")
    b = correct_exposure(img, method="clahe", clip_limit=4.0, tile_grid=4)
    assert a.params["exposure"] == {
        "method": "clahe",
        "clip_limit": 2.0,
        "tile_grid": 8,
        "channel": "L*",
    }
    assert b.params["exposure"]["clip_limit"] == 4.0
    assert not np.array_equal(a.image, b.image)


def test_solve_gamma_is_monotone_and_clamped() -> None:
    gray = np.tile(np.arange(256, dtype=np.uint8), (4, 1))
    assert solve_gamma(gray, 127.5, 0.25, 4.0) == pytest.approx(1.0, abs=1e-6)
    assert solve_gamma(gray, 200.0, 0.25, 4.0) < 1.0 < solve_gamma(gray, 60.0, 0.25, 4.0)
    black = np.zeros((8, 8), np.uint8)
    assert solve_gamma(black, 118.0, 0.25, 4.0) == 0.25


@pytest.mark.parametrize("method", METHODS)
def test_gray_input_is_expanded_and_stays_neutral(method: str) -> None:
    gray = _scene(0.35)[:, :, 1]
    r = correct_exposure(gray, method=method)
    assert r.image.shape == (*gray.shape, 3)
    spread = r.image.astype(int).max(axis=2) - r.image.astype(int).min(axis=2)
    assert spread.max() <= 2


def test_bgra_is_refused() -> None:
    with pytest.raises(InvalidImageError, match="alpha"):
        correct_exposure(np.zeros((16, 16, 4), np.uint8))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "histogram"},
        {"method": 3},
        {"target_mean": 0},
        {"target_mean": 255},
        {"target_mean": float("nan")},
        {"tolerance": -1},
        {"min_gamma": 0},
        {"min_gamma": 1.5},
        {"max_gamma": 0.5},
        {"method": "clahe", "clip_limit": 0},
        {"method": "clahe", "tile_grid": 0},
        {"method": "clahe", "tile_grid": 2.5},
        {"method": "stretch", "low_percentile": 99, "high_percentile": 1},
        {"method": "stretch", "low_percentile": -1},
        {"method": "stretch", "high_percentile": 101},
        {"method": "stretch", "low_percentile": 50, "high_percentile": 50},
    ],
)
def test_invalid_parameters_are_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidParameterError):
        correct_exposure(_scene(0.5, 32), **kwargs)  # type: ignore[arg-type]
