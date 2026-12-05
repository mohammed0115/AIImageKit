"""EXIF orientation 1-8, pixel-exact (AII-DEF-006).

Oracle: numpy array operations written from the EXIF 2.32 definition of the Orientation tag
(the transform that brings the stored raster upright), applied to the stored pixels.
"""

from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from aiimagekit.io import load_image

Arr = npt.NDArray[np.uint8]

#: tag -> stored-to-display transform on an H x W x C array (row 0 = top, col 0 = left).
ORACLES: dict[int, Callable[[Arr], Arr]] = {
    1: lambda a: a,
    2: np.fliplr,  # mirrored horizontally
    3: lambda a: np.rot90(a, 2),
    4: np.flipud,  # mirrored vertically
    5: lambda a: a.transpose(1, 0, 2),  # mirror about the main diagonal
    6: lambda a: np.rot90(a, -1),  # 90 deg clockwise
    7: lambda a: np.rot90(a, 2).transpose(1, 0, 2),  # mirror about the anti-diagonal
    8: lambda a: np.rot90(a, 1),  # 90 deg counter-clockwise
}


def _stored(h: int = 13, w: int = 21) -> Arr:
    """Random RGB raster with no symmetry (odd, unequal sides)."""
    return np.random.default_rng(7).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _exif(tag: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = tag
    return exif.tobytes()


def _encode(arr: Arr, fmt: str, tag: int) -> bytes:
    buf = io.BytesIO()
    kw: dict[str, object] = {"exif": _exif(tag)}
    if fmt == "JPEG":
        kw["quality"] = 95
    Image.fromarray(arr, "RGB").save(buf, format=fmt, **kw)
    return buf.getvalue()


def test_oracles_are_the_eight_distinct_dihedral_maps() -> None:
    a = _stored()
    outs = [ORACLES[t](a).tobytes() + bytes(ORACLES[t](a).shape) for t in range(1, 9)]
    assert len(set(outs)) == 8


@pytest.mark.parametrize("tag", range(1, 9))
def test_png_orientation_is_pixel_exact(tag: int) -> None:
    stored = _stored()
    got = load_image(_encode(stored, "PNG", tag))
    assert got.exif_orientation == tag
    assert got.orientation_applied == (tag != 1)
    assert got.original_size == (21, 13)
    np.testing.assert_array_equal(got.rgb, ORACLES[tag](stored))
    np.testing.assert_array_equal(got.bgr, ORACLES[tag](stored)[:, :, ::-1])


@pytest.mark.parametrize("tag", [2, 4, 5, 7])
def test_jpeg_mirrored_orientation_is_pixel_exact(tag: int) -> None:
    """JPEG is lossy, so the oracle input is the same file decoded without orientation."""
    data = _encode(_stored(16, 24), "JPEG", tag)
    raw = load_image(data, apply_exif_orientation=False)
    assert not raw.orientation_applied
    got = load_image(data)
    assert got.exif_orientation == tag
    np.testing.assert_array_equal(got.rgb, ORACLES[tag](raw.rgb))


@pytest.mark.parametrize("tag", [2, 4, 5, 7])
def test_tiff_mirrored_orientation_is_pixel_exact(tag: int) -> None:
    stored = _stored()
    buf = io.BytesIO()
    Image.fromarray(stored, "RGB").save(buf, format="TIFF", exif=_exif(tag))
    got = load_image(buf.getvalue())
    assert got.exif_orientation == tag
    np.testing.assert_array_equal(got.rgb, ORACLES[tag](stored))


@pytest.mark.parametrize("compression", [None, "tiff_lzw"])
@pytest.mark.parametrize("tag", [5, 6, 7, 8])
def test_tiff_orientation_can_be_left_alone(tag: int, compression: str | None) -> None:
    """Pillow's TIFF decoder rotates on load; the loader must still honour the switch."""
    stored = _stored()
    buf = io.BytesIO()
    Image.fromarray(stored, "RGB").save(
        buf, format="TIFF", exif=_exif(tag), compression=compression
    )
    raw = load_image(buf.getvalue(), apply_exif_orientation=False)
    assert raw.exif_orientation == tag
    assert not raw.orientation_applied
    assert raw.original_size == (21, 13)
    np.testing.assert_array_equal(raw.rgb, stored)
    upright = load_image(buf.getvalue())
    np.testing.assert_array_equal(upright.rgb, ORACLES[tag](stored))


@pytest.mark.parametrize("tag", [2, 5, 7])
def test_webp_lossless_mirrored_orientation_is_pixel_exact(tag: int) -> None:
    stored = _stored()
    buf = io.BytesIO()
    Image.fromarray(stored, "RGB").save(buf, format="WEBP", lossless=True, exif=_exif(tag))
    got = load_image(buf.getvalue())
    assert got.exif_orientation == tag
    np.testing.assert_array_equal(got.rgb, ORACLES[tag](stored))
