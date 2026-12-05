"""Safe loading. Oracles: hand-built files whose content is known exactly."""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aiimagekit.core import (
    ImageLoadError,
    ImageTooLargeError,
    LoadLimits,
    UnsupportedFormatError,
)
from aiimagekit.core.exceptions import AIImageKitError, InvalidParameterError
from aiimagekit.io import load_image, sniff_format

from .icc_builder import linear_srgb_profile


def _png(img: Image.Image, **kw: object) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", **kw)
    return buf.getvalue()


def _halves(w: int = 40, h: int = 20) -> Image.Image:
    """Left half red, right half blue (RGB)."""
    arr = np.zeros((h, w, 3), np.uint8)
    arr[:, : w // 2] = (255, 0, 0)
    arr[:, w // 2 :] = (0, 0, 255)
    return Image.fromarray(arr, "RGB")


def test_png_round_trip_is_exact_and_bgr() -> None:
    arr = np.random.default_rng(0).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    got = load_image(_png(Image.fromarray(arr, "RGB")))
    assert got.source_format == "PNG"
    assert got.size == (32, 24)
    np.testing.assert_array_equal(got.rgb, arr)
    np.testing.assert_array_equal(got.bgr, arr[:, :, ::-1])
    assert got.warnings == ()


def test_path_and_stream_sources(tmp_path: Path) -> None:
    data = _png(_halves())
    p = tmp_path / "x.png"
    p.write_bytes(data)
    a = load_image(p)
    b = load_image(str(p))
    c = load_image(io.BytesIO(data))
    np.testing.assert_array_equal(a.bgr, b.bgr)
    np.testing.assert_array_equal(a.bgr, c.bgr)


def test_missing_file_is_a_library_error(tmp_path: Path) -> None:
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "nope.png")


@pytest.mark.parametrize(
    ("data", "name"),
    [
        (b"GIF89a" + b"\0" * 20, "GIF"),
        (b"%PDF-1.7 ...", "PDF"),
        (b"\0\0\0\x18ftypheic" + b"\0" * 8, "HEIF"),
    ],
)
def test_known_but_disallowed_formats_are_refused_by_name(data: bytes, name: str) -> None:
    assert sniff_format(data) == name
    with pytest.raises(UnsupportedFormatError, match=name):
        load_image(data)


def test_unknown_bytes_are_refused() -> None:
    with pytest.raises(UnsupportedFormatError):
        load_image(b"hello, this is not an image at all")


def test_allow_list_is_a_parameter() -> None:
    data = _png(_halves())
    with pytest.raises(UnsupportedFormatError):
        load_image(data, LoadLimits(allowed_formats=frozenset({"JPEG"})))


def test_byte_limit() -> None:
    data = _png(_halves())
    with pytest.raises(ImageTooLargeError):
        load_image(data, LoadLimits(max_bytes=len(data) - 1))
    with pytest.raises(ImageTooLargeError):
        load_image(io.BytesIO(data), LoadLimits(max_bytes=len(data) - 1))


def test_dimension_and_pixel_limits() -> None:
    data = _png(_halves(40, 20))
    with pytest.raises(ImageTooLargeError):
        load_image(data, LoadLimits(max_width=39))
    with pytest.raises(ImageTooLargeError):
        load_image(data, LoadLimits(max_height=19))
    with pytest.raises(ImageTooLargeError):
        load_image(data, LoadLimits(max_pixels=799))
    assert load_image(data, LoadLimits(max_pixels=800)).size == (40, 20)


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def test_decompression_bomb_is_refused_from_the_header() -> None:
    """A 100 000 x 100 000 PNG declared in ~60 bytes: must fail before any decoding."""
    ihdr = struct.pack(">IIBBBBB", 100_000, 100_000, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\0" * 64)
    bomb = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat)
    bomb += _chunk(b"IEND", b"")
    big = LoadLimits(max_width=200_000, max_height=200_000)
    with pytest.raises(ImageTooLargeError, match="decompression-bomb"):
        load_image(bomb, big)
    with pytest.raises(ImageTooLargeError):
        load_image(bomb)


def test_truncated_and_corrupt_files() -> None:
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(buf, format="JPEG")
    jpg = buf.getvalue()
    with pytest.raises(ImageLoadError):
        load_image(jpg[: len(jpg) // 2])
    with pytest.raises(ImageLoadError):
        load_image(b"\x89PNG\r\n\x1a\n" + b"\0" * 40)
    with pytest.raises(ImageLoadError):
        load_image(b"")


def test_all_errors_share_the_library_base() -> None:
    for exc in (ImageLoadError, ImageTooLargeError, UnsupportedFormatError):
        assert issubclass(exc, AIImageKitError)
    with pytest.raises(InvalidParameterError):
        LoadLimits(max_pixels=0)


@pytest.mark.parametrize(
    ("orientation", "size", "top_left_rgb"),
    [
        (1, (40, 20), (255, 0, 0)),
        (3, (40, 20), (0, 0, 255)),  # 180°: right half (blue) moves to the left
        (6, (20, 40), (255, 0, 0)),  # rotate 90° CW to display: stored left → top
        (8, (20, 40), (0, 0, 255)),  # rotate 90° CCW: stored right → top
    ],
)
def test_exif_orientation(
    orientation: int, size: tuple[int, int], top_left_rgb: tuple[int, ...]
) -> None:
    img = _halves()
    exif = Image.Exif()
    exif[0x0112] = orientation
    got = load_image(_png(img, exif=exif.tobytes()))
    assert got.exif_orientation == orientation
    assert got.orientation_applied == (orientation != 1)
    assert got.original_size == (40, 20)
    assert got.size == size
    assert tuple(int(v) for v in got.rgb[0, 0]) == top_left_rgb


def test_exif_orientation_can_be_left_alone() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6
    got = load_image(_png(_halves(), exif=exif.tobytes()), apply_exif_orientation=False)
    assert got.size == (40, 20)
    assert not got.orientation_applied


def _srgb_encode(lin: float) -> float:
    return 12.92 * lin if lin <= 0.0031308 else 1.055 * lin ** (1 / 2.4) - 0.055


@pytest.mark.parametrize("v", [32, 64, 128, 200])
def test_icc_profile_is_converted_to_srgb(v: int) -> None:
    """Linear-gamma profile with sRGB primaries: expected = 255 * srgb_encode(v / 255)."""
    img = Image.fromarray(np.full((16, 16, 3), v, np.uint8), "RGB")
    got = load_image(_png(img, icc_profile=linear_srgb_profile()))
    assert got.icc_profile_present
    assert got.converted_to_srgb
    assert got.icc_profile_description == "Linear sRGB test"
    expected = 255 * _srgb_encode(v / 255)
    assert np.abs(got.rgb.astype(float) - expected).max() <= 2.0


def test_icc_conversion_can_be_switched_off() -> None:
    img = Image.fromarray(np.full((16, 16, 3), 128, np.uint8), "RGB")
    got = load_image(_png(img, icc_profile=linear_srgb_profile()), convert_to_srgb=False)
    assert not got.converted_to_srgb
    assert int(got.rgb[0, 0, 0]) == 128
    assert any("ignored" in w for w in got.warnings)


def test_unreadable_icc_profile_is_a_warning_not_a_crash() -> None:
    img = Image.fromarray(np.full((16, 16, 3), 90, np.uint8), "RGB")
    got = load_image(_png(img, icc_profile=b"garbage-profile-bytes" * 8))
    assert not got.converted_to_srgb
    assert int(got.rgb[0, 0, 0]) == 90
    assert any("ICC" in w for w in got.warnings)


def test_sixteen_bit_gray_is_scaled_to_eight_bits() -> None:
    arr = np.array([[0, 257 * 100, 65535, 257 * 7]] * 8, dtype=np.uint16)
    arr = np.tile(arr, (1, 2))
    got = load_image(_png(Image.fromarray(arr)))
    np.testing.assert_array_equal(got.bgr[0, :4, 0], [0, 100, 255, 7])
    assert any("8 bits" in w for w in got.warnings)


def test_alpha_is_dropped_with_a_warning() -> None:
    arr = np.zeros((10, 10, 4), np.uint8)
    arr[..., 0] = 200
    arr[..., 3] = 0
    got = load_image(_png(Image.fromarray(arr, "RGBA")))
    assert int(got.rgb[0, 0, 0]) == 200
    assert any("alpha" in w for w in got.warnings)


def test_multi_frame_uses_the_first_frame() -> None:
    frames = [Image.fromarray(np.full((12, 12, 3), v, np.uint8)) for v in (10, 220)]
    buf = io.BytesIO()
    frames[0].save(buf, format="TIFF", save_all=True, append_images=frames[1:])
    got = load_image(buf.getvalue())
    assert got.n_frames == 2
    assert int(got.bgr[0, 0, 0]) == 10


def test_to_dict_is_json_ready() -> None:
    import json

    d = load_image(_png(_halves())).to_dict()
    assert json.loads(json.dumps(d))["size"] == [40, 20]


def test_rgb_property_is_a_fresh_rgb_uint8_copy() -> None:
    """AII-DEF-004. Oracle: Pillow's own RGB decode of the same PNG."""
    arr = np.random.default_rng(3).integers(0, 256, (9, 11, 3), dtype=np.uint8)
    got = load_image(_png(Image.fromarray(arr, "RGB")))
    rgb = got.rgb
    assert rgb.dtype == np.uint8
    assert rgb.shape == (9, 11, 3)
    assert rgb.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        rgb, np.asarray(Image.open(io.BytesIO(_png(Image.fromarray(arr, "RGB")))))
    )
    assert not np.shares_memory(rgb, got.bgr)


def test_rgb_alias_is_exported() -> None:
    import typing

    from aiimagekit.core import RGBImage
    from aiimagekit.io.loader import LoadedImage

    hints = typing.get_type_hints(LoadedImage.__dict__["rgb"].fget)
    assert hints["return"] == RGBImage
