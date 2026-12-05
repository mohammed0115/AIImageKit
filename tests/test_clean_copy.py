"""Clean copies (``save_clean`` / ``strip_metadata``): upright pixels, ICC kept, no metadata.

Oracles: files built with every metadata block the loader reports (hand-built JPEG segments
and Pillow-written EXIF / PNG text / TIFF tags) carrying a marker value; the copy is checked
three ways: the library's own presence report, Pillow's view of the file, and a raw byte scan
for the marker values and the block signatures.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import aiimagekit as aik
from aiimagekit.core import InvalidParameterError, LoadLimits
from aiimagekit.core.exceptions import ImageTooLargeError
from aiimagekit.io import (
    CLEAN_FORMATS,
    IDENTIFYING_METADATA,
    load_image,
    save_clean,
    strip_metadata,
)

from .icc_builder import linear_srgb_profile
from .test_metadata import SECRET, hand_built_jpeg

#: Signatures of metadata containers that must not survive in a clean copy.
_BLOCK_SIGNATURES = (b"Exif\0\0", b"http://ns.adobe.com/xap", b"Photoshop 3.0", b"8BIM")


#: TIFF tags that describe the raster (TIFF 6.0 baseline) plus the ICC profile (34675).
_TIFF_LAYOUT_TAGS = {256, 257, 258, 259, 262, 273, 277, 278, 279, 282, 283, 284, 296, 34675}


def _pattern(w: int = 48, h: int = 32) -> np.ndarray:
    """Asymmetric RGB pattern: any flip or rotation changes it."""
    arr = np.zeros((h, w, 3), np.uint8)
    arr[: h // 2, : w // 3] = (220, 30, 30)
    arr[h // 2 :, w // 3 :] = (30, 30, 220)
    arr[0, -1] = (0, 255, 0)
    return arr


def _full_exif(orientation: int = 1) -> Image.Exif:
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = SECRET  # Make
    exif[0x013B] = SECRET  # Artist
    exif[0x010E] = SECRET  # ImageDescription
    exif[0x8769] = {0xA431: SECRET, 0xA420: SECRET, 0x927C: SECRET.encode()}
    exif[0x8825] = {1: "N", 2: (12.0, 34.0, 56.78)}  # GPS
    return exif


def _assert_clean(data: bytes, *, icc_expected: bool) -> None:
    got = load_image(data)
    assert got.identifying_metadata == frozenset()
    assert got.metadata_present == (frozenset({"icc"}) if icc_expected else frozenset())
    assert not got.gps_present
    assert SECRET.encode() not in data
    for sig in _BLOCK_SIGNATURES:
        assert sig not in data
    im = Image.open(io.BytesIO(data))
    if im.format == "TIFF":  # a TIFF's IFD0 is its structure: only baseline layout tags
        assert set(im.getexif()) <= _TIFF_LAYOUT_TAGS, sorted(im.getexif())
    else:
        assert not im.getexif()
    assert "exif" not in im.info
    assert "xmp" not in im.info
    assert "comment" not in im.info


@pytest.mark.parametrize("kw", [{"gps": True, "xmp": True, "iptc": True, "com": True}])
def test_hand_built_jpeg_blocks_are_all_dropped(kw: dict[str, bool]) -> None:
    src = hand_built_jpeg(**kw)
    before = load_image(src)
    assert {"gps", "xmp", "iptc", "comment"} <= before.identifying_metadata
    out = strip_metadata(src)
    _assert_clean(out, icc_expected=False)
    assert Image.open(io.BytesIO(out)).format == "JPEG"


@pytest.mark.parametrize("fmt", sorted(CLEAN_FORMATS))
@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_every_format_is_upright_keeps_icc_and_drops_metadata(fmt: str, orientation: int) -> None:
    icc = linear_srgb_profile()
    buf = io.BytesIO()
    Image.fromarray(_pattern(), "RGB").save(
        buf, format="PNG", exif=_full_exif(orientation).tobytes(), icc_profile=icc
    )
    src = buf.getvalue()
    before = load_image(src, convert_to_srgb=False)
    assert {"gps", "owner", "serial_number", "unique_id", "maker_notes", "description"} <= (
        before.identifying_metadata
    )
    out = io.BytesIO()
    rec = save_clean(src, out, format=fmt)
    data = out.getvalue()
    _assert_clean(data, icc_expected=True)
    assert Image.open(io.BytesIO(data)).info.get("icc_profile") == icc
    assert rec.icc_kept
    assert not rec.converted_to_srgb
    assert rec.format == fmt
    assert rec.exif_orientation == orientation
    assert before.metadata_present - {"icc"} == rec.removed
    assert IDENTIFYING_METADATA & before.metadata_present <= rec.removed
    after = load_image(data, convert_to_srgb=False)
    assert after.exif_orientation == 1
    assert after.size == before.size == rec.size  # upright, without an orientation tag
    if fmt != "JPEG":  # lossless formats: the very same upright pixels, unconverted
        np.testing.assert_array_equal(after.bgr, before.bgr)
    else:
        assert np.abs(after.bgr.astype(int) - before.bgr.astype(int)).mean() < 3


def test_keep_icc_false_converts_to_srgb_and_embeds_nothing() -> None:
    icc = linear_srgb_profile()
    buf = io.BytesIO()
    Image.fromarray(_pattern(), "RGB").save(buf, format="PNG", icc_profile=icc)
    rec_out = io.BytesIO()
    rec = save_clean(buf.getvalue(), rec_out, format="PNG", keep_icc=False)
    assert rec.converted_to_srgb
    assert not rec.icc_kept
    assert rec.removed == frozenset({"icc"})
    _assert_clean(rec_out.getvalue(), icc_expected=False)
    # Same pixels as the library's own sRGB conversion.
    np.testing.assert_array_equal(
        load_image(rec_out.getvalue()).bgr, load_image(buf.getvalue()).bgr
    )


def test_png_text_and_tiff_tags_are_dropped(tmp_path: Path) -> None:
    from PIL import PngImagePlugin, TiffImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text("Author", SECRET)
    p = tmp_path / "in.png"
    Image.fromarray(_pattern(), "RGB").save(p, pnginfo=info)
    assert "comment" in load_image(p).metadata_present
    dest = tmp_path / "out.png"
    save_clean(p, dest)
    _assert_clean(dest.read_bytes(), icc_expected=False)

    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[315] = SECRET  # Artist
    t = tmp_path / "in.tif"
    Image.fromarray(_pattern(), "RGB").save(t, tiffinfo=ifd)
    assert "owner" in load_image(t).metadata_present
    out = tmp_path / "out.tiff"  # format from the suffix
    assert save_clean(t, out).format == "TIFF"
    _assert_clean(out.read_bytes(), icc_expected=False)


def test_format_choice_and_errors(tmp_path: Path) -> None:
    src = hand_built_jpeg(gps=True)
    assert save_clean(src, tmp_path / "a.webp").format == "WEBP"
    assert save_clean(src, tmp_path / "a.bin").format == "JPEG"  # source format
    assert save_clean(src, tmp_path / "a.png", format="jpg").format == "JPEG"
    with pytest.raises(InvalidParameterError):
        save_clean(src, tmp_path / "a.bmp", format="BMP")
    with pytest.raises(InvalidParameterError):
        strip_metadata(src, quality=0)
    with pytest.raises(ImageTooLargeError):  # the source goes through the loader's limits
        strip_metadata(src, limits=LoadLimits(max_bytes=10))


def test_top_level_exports() -> None:
    assert aik.save_clean is save_clean
    assert aik.strip_metadata is strip_metadata
