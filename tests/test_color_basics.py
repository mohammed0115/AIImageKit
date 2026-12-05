"""Colour conversions and Delta-E against published reference data."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from aiimagekit.color import (
    bgr_u8_to_lab,
    compare_colors,
    delta_e_76,
    delta_e_2000,
    lab_to_bgr_u8,
    lab_to_hex,
    lab_to_linear_rgb,
    linear_rgb_to_lab,
    srgb_decode,
    srgb_decode_u8,
    srgb_encode,
)

from .sharma_2005 import SHARMA_2005


@pytest.mark.parametrize(("lab1", "lab2", "expected"), SHARMA_2005)
def test_ciede2000_matches_sharma_2005(lab1, lab2, expected) -> None:  # type: ignore[no-untyped-def]
    assert float(delta_e_2000(lab1, lab2)) == pytest.approx(expected, abs=5e-5)
    assert float(delta_e_2000(lab2, lab1)) == pytest.approx(expected, abs=5e-5)


def test_ciede2000_vectorised_equals_scalar() -> None:
    a = np.array([p[0] for p in SHARMA_2005])
    b = np.array([p[1] for p in SHARMA_2005])
    vec = delta_e_2000(a, b)
    assert vec.shape == (len(SHARMA_2005),)
    np.testing.assert_allclose(vec, [p[2] for p in SHARMA_2005], atol=5e-5)


def test_delta_e_76_is_euclidean() -> None:
    assert float(delta_e_76((50, 0, 0), (53, 4, 0))) == pytest.approx(5.0)
    assert compare_colors((50, 10, 10), (50, 10, 10)) == 0.0


# Published sRGB (D65) primaries in CIELAB (e.g. B. Lindbloom's calculator, D65 white).
PRIMARIES = [
    ((255, 255, 255), (100.0, 0.0, 0.0)),
    ((0, 0, 0), (0.0, 0.0, 0.0)),
    ((255, 0, 0), (53.2408, 80.0925, 67.2032)),
    ((0, 255, 0), (87.7347, -86.1827, 83.1793)),
    ((0, 0, 255), (32.2970, 79.1875, -107.8602)),
]


@pytest.mark.parametrize(("rgb", "lab"), PRIMARIES)
def test_srgb_to_lab_published_values(rgb: tuple[int, int, int], lab: tuple[float, ...]) -> None:
    got = bgr_u8_to_lab(np.array(rgb[::-1], dtype=np.uint8))
    np.testing.assert_allclose(got, lab, atol=0.05)


def test_lab_agrees_with_opencv_on_random_colours() -> None:
    """OpenCV's float BGR->Lab is an independent implementation of the same standards.

    OpenCV approximates (interpolated gamma table, a/b on a 1/64 grid), so it agrees to
    ~0.35 per channel and < 0.4 dE2000 - far below any colour decision threshold.
    """
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 256, (500, 1, 3), dtype=np.uint8)
    ours = bgr_u8_to_lab(bgr)
    cv = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).astype(np.float64)
    assert np.abs(ours - cv).max() < 0.4
    assert float(delta_e_2000(ours, cv).max()) < 0.4


def test_round_trips() -> None:
    rng = np.random.default_rng(1)
    lin = rng.random((200, 3))
    np.testing.assert_allclose(lab_to_linear_rgb(linear_rgb_to_lab(lin)), lin, atol=1e-10)
    enc = rng.random(100)
    np.testing.assert_allclose(srgb_encode(srgb_decode(enc)), enc, atol=1e-12)
    bgr = rng.integers(0, 256, (300, 3), dtype=np.uint8)
    np.testing.assert_array_equal(lab_to_bgr_u8(bgr_u8_to_lab(bgr)), bgr)


def test_decode_lut_is_exact() -> None:
    v = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(srgb_decode_u8(v), srgb_decode(v / 255.0))


def test_hex() -> None:
    assert lab_to_hex((100.0, 0.0, 0.0)) == "#FFFFFF"
    assert lab_to_hex(bgr_u8_to_lab(np.array([0, 0, 255], np.uint8))) == "#FF0000"
