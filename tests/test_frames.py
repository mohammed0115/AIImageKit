"""Multi-frame limit (AII-DEF-002, IO-09). Oracle: hand-built TIFF files with a known IFD chain."""

from __future__ import annotations

import io
import struct
import time

import numpy as np
import pytest
from PIL import Image

from aiimagekit.core import ImageTooLargeError, InvalidParameterError, LoadLimits
from aiimagekit.io import load_image

_IFD_ENTRIES = 8
_IFD_SIZE = 2 + 12 * _IFD_ENTRIES + 4


def hand_built_tiff(values: list[int], *, loop_back: bool = False) -> bytes:
    """Little-endian TIFF, one 1x1 8-bit grey page per value, pages chained by IFD offsets.

    With ``loop_back`` the last IFD points back to the first (a circular chain).
    """
    n = len(values)
    first_ifd = 8
    pixels_at = first_ifd + n * _IFD_SIZE
    out = bytearray(b"II*\x00" + struct.pack("<I", first_ifd))
    for i in range(n):
        here = first_ifd + i * _IFD_SIZE
        nxt = here + _IFD_SIZE if i < n - 1 else (first_ifd if loop_back else 0)
        entries = [
            (256, 3, 1, 1),  # ImageWidth
            (257, 3, 1, 1),  # ImageLength
            (258, 3, 1, 8),  # BitsPerSample
            (259, 3, 1, 1),  # Compression: none
            (262, 3, 1, 1),  # Photometric: black is zero
            (273, 4, 1, pixels_at + i),  # StripOffsets
            (278, 3, 1, 1),  # RowsPerStrip
            (279, 4, 1, 1),  # StripByteCounts
        ]
        out += struct.pack("<H", len(entries))
        for tag, typ, count, value in entries:
            packed = struct.pack("<H", value) + b"\0\0" if typ == 3 else struct.pack("<I", value)
            out += struct.pack("<HHI", tag, typ, count) + packed
        out += struct.pack("<I", nxt)
    out += bytes(values)
    return bytes(out)


def test_hand_built_tiff_is_what_it_claims() -> None:
    """Sanity of the oracle itself, read by Pillow."""
    im = Image.open(io.BytesIO(hand_built_tiff([10, 20, 30])))
    assert im.n_frames == 3
    im.seek(2)
    assert im.getpixel((0, 0)) == 30


def test_default_limit_is_sane_and_validated() -> None:
    assert 1 <= LoadLimits().max_frames <= 1000
    with pytest.raises(InvalidParameterError):
        LoadLimits(max_frames=0)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_frames_up_to_the_limit_load_the_first(n: int) -> None:
    got = load_image(hand_built_tiff([40 + i for i in range(n)]), LoadLimits(max_frames=5))
    assert got.n_frames == n
    assert got.frame_index == 0
    assert got.size == (1, 1)
    assert int(got.bgr[0, 0, 0]) == 40  # first page, not the last
    assert got.to_dict()["n_frames"] == n
    assert got.to_dict()["frame_index"] == 0
    assert (n > 1) == any("frames" in w for w in got.warnings)


def test_one_frame_over_the_limit_is_refused_with_fields() -> None:
    with pytest.raises(ImageTooLargeError) as info:
        load_image(hand_built_tiff(list(range(6))), LoadLimits(max_frames=5))
    e = info.value
    assert (e.limit_name, e.limit_value, e.unit) == ("max_frames", 5, "frames")
    assert e.code == "limit.image_too_large"


def test_ten_thousand_page_tiff_is_refused_quickly() -> None:
    data = hand_built_tiff([0] * 10_000)
    t0 = time.perf_counter()
    with pytest.raises(ImageTooLargeError):
        load_image(data)
    assert time.perf_counter() - t0 < 1.0


def test_circular_ifd_chain_terminates() -> None:
    data = hand_built_tiff([1, 2, 3], loop_back=True)
    for lim in (LoadLimits(), LoadLimits(max_frames=2)):
        try:
            got = load_image(data, lim)
        except ImageTooLargeError:
            continue
        assert got.n_frames <= lim.max_frames
        assert int(got.bgr[0, 0, 0]) == 1


def _apng(n: int) -> bytes:
    frames = [Image.fromarray(np.full((8, 8, 3), 10 * (i + 1), np.uint8)) for i in range(n)]
    buf = io.BytesIO()
    frames[0].save(buf, format="PNG", save_all=True, append_images=frames[1:])
    return buf.getvalue()


def test_animated_png_count_from_header() -> None:
    got = load_image(_apng(3), LoadLimits(max_frames=3))
    assert got.n_frames == 3
    assert int(got.bgr[0, 0, 0]) == 10
    with pytest.raises(ImageTooLargeError) as info:
        load_image(_apng(3), LoadLimits(max_frames=2))
    assert info.value.observed_value == 3


def test_animated_webp_limit() -> None:
    frames = [Image.fromarray(np.full((8, 8, 3), 60 * (i + 1), np.uint8)) for i in range(3)]
    buf = io.BytesIO()
    frames[0].save(buf, format="WEBP", save_all=True, append_images=frames[1:], lossless=True)
    got = load_image(buf.getvalue())
    assert got.n_frames == 3
    assert int(got.bgr[0, 0, 0]) == 60
    with pytest.raises(ImageTooLargeError):
        load_image(buf.getvalue(), LoadLimits(max_frames=2))
