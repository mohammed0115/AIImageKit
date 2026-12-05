"""Denoising (aiimagekit.enhance.denoise) on synthetic images with known noise."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from aiimagekit.core import ERROR_CODES, InvalidImageError, InvalidParameterError
from aiimagekit.enhance import MEASURE_ON_ORIGINAL_NOTE, DenoiseMethod, denoise
from aiimagekit.quality import immerkaer_sigma

from .synth import add_noise, detailed_bgr

METHODS = [m.value for m in DenoiseMethod]


def _step_edge(n: int = 256, lo: int = 60, hi: int = 190) -> np.ndarray:
    img = np.full((n, n, 3), lo, np.uint8)
    img[:, n // 2 :] = hi
    return img


def _edge_step(bgr: np.ndarray) -> float:
    """Median one-pixel luma step across the vertical edge at the centre column."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c = g.shape[1] // 2
    return float(np.median(g[:, c] - g[:, c - 1]))


def _gray_sigma(bgr: np.ndarray) -> float:
    return immerkaer_sigma(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), exclude_edges=True)


@pytest.mark.parametrize("method", METHODS)
def test_deterministic_and_input_untouched(method: str) -> None:
    noisy = add_noise(detailed_bgr(1, 128), 8.0, seed=3)
    keep = noisy.copy()
    a = denoise(noisy, method=method)
    b = denoise(noisy.copy(), method=method)
    assert a.image.tobytes() == b.image.tobytes()
    assert a.to_dict() == b.to_dict()
    assert np.array_equal(noisy, keep)
    assert a.image is not noisy
    assert not np.shares_memory(a.image, noisy)
    assert a.image.dtype == np.uint8
    assert a.image.shape == noisy.shape


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sigma", [5.0, 10.0, 20.0])
def test_noise_estimate_drops(method: str, sigma: float) -> None:
    noisy = add_noise(_step_edge(), sigma, seed=1)
    r = denoise(noisy, method=method)
    assert r.after.noise_sigma < 0.5 * r.before.noise_sigma
    assert r.before.noise_sigma == pytest.approx(_gray_sigma(noisy))
    assert r.after.noise_sigma == pytest.approx(_gray_sigma(r.image))


@pytest.mark.parametrize("method", ["nl_means", "bilateral"])
@pytest.mark.parametrize("sigma", [5.0, 10.0, 20.0])
def test_edge_preserving_methods_keep_a_step_edge(method: str, sigma: float) -> None:
    clean = _step_edge()
    r = denoise(add_noise(clean, sigma, seed=1), method=method)
    assert _edge_step(r.image) >= 0.8 * _edge_step(clean)


def test_gaussian_softens_the_edge_as_documented() -> None:
    clean = _step_edge()
    r = denoise(add_noise(clean, 10.0, seed=1), method="gaussian")
    assert _edge_step(r.image) < 0.6 * _edge_step(clean)


def test_record_and_defaults() -> None:
    noisy = add_noise(_step_edge(), 10.0, seed=2)
    r = denoise(noisy)
    (step,) = r.steps
    assert step.operation == "denoise"
    assert step.method == "nl_means"
    assert step.applied
    assert step.params["template_window"] == 7
    assert step.params["search_window"] == 21
    assert step.params["strength_source"] == "auto"
    assert 3.0 <= step.params["h"] <= 20.0
    assert step.params["h"] == pytest.approx(r.before.noise_sigma, abs=1e-5)
    assert r.params == {"denoise": {"method": "nl_means", **step.params}}
    assert r.note == MEASURE_ON_ORIGINAL_NOTE
    json.dumps(r.to_dict())
    assert "image" not in r.to_dict()


def test_auto_strength_is_clamped() -> None:
    clean = _step_edge()
    assert denoise(clean).steps[0].params["h"] == 3.0
    assert denoise(clean, method="bilateral").steps[0].params["sigma_color"] == 10.0
    assert denoise(clean, method="gaussian").steps[0].params["sigma"] == 1.0


def test_given_strength_is_used() -> None:
    noisy = add_noise(_step_edge(), 10.0, seed=2)
    r = denoise(noisy, strength=12, method=DenoiseMethod.NL_MEANS)
    assert r.steps[0].params["h"] == 12.0
    assert r.steps[0].params["strength_source"] == "given"
    weak = denoise(noisy, strength=2.0)
    assert weak.after.noise_sigma > r.after.noise_sigma
    g = denoise(noisy, method="gaussian", strength=2.5)
    assert g.steps[0].params == {"sigma": 2.5, "strength_source": "given"}


def test_gray_input_is_expanded_like_the_rest_of_the_library() -> None:
    gray = add_noise(_step_edge()[:, :, 0], 10.0, seed=4)
    r = denoise(gray)
    assert r.image.shape == (*gray.shape, 3)
    assert np.array_equal(r.image[:, :, 0], r.image[:, :, 1])
    assert np.array_equal(r.image[:, :, 0], r.image[:, :, 2])


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((32, 32, 4), np.uint8),
        np.zeros((32, 32, 3), np.uint16),
        np.zeros((32, 32, 3), np.float32),
        np.zeros((4, 4, 3), np.uint8),
        np.zeros((32, 32, 2), np.uint8),
    ],
)
def test_bad_images_are_refused(bad: np.ndarray) -> None:
    with pytest.raises(InvalidImageError) as e:
        denoise(bad)
    assert ERROR_CODES[e.value.code] is InvalidImageError


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "median"},
        {"method": None},
        {"strength": 0},
        {"strength": -1.0},
        {"strength": float("nan")},
        {"strength": float("inf")},
        {"strength": True},
        {"strength": "5"},
        {"strength": 300},
        {"template_window": 8},
        {"template_window": 1},
        {"template_window": 7.0},
        {"search_window": 5, "template_window": 7},
        {"search_window": 101},
        {"method": "bilateral", "sigma_space": 0},
        {"method": "gaussian", "strength": 60},
    ],
)
def test_invalid_parameters_are_refused(kwargs: dict[str, object]) -> None:
    img = detailed_bgr(0, 32)
    with pytest.raises(InvalidParameterError):
        denoise(img, **kwargs)  # type: ignore[arg-type]
