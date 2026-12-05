"""Metadata presence for privacy (AII-DEF-003, IO-07).

Oracle: hand-built JPEG segments (APP1 EXIF with a GPS IFD, APP1 XMP, APP13 IPTC, COM) whose
content is known byte for byte, plus Pillow-written EXIF/TIFF/PNG tags. The library must
report the *kinds* present and never any value.
"""

from __future__ import annotations

import io
import json
import struct

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

import aiimagekit as aik
from aiimagekit.context import validate_context
from aiimagekit.io import IDENTIFYING_METADATA, METADATA_KINDS, load_image

SECRET = "QZXSECRETVALUE"  # must never appear in any output
LAT = (12, 34, 5678)  # 12 deg 34 min 56.78 sec, as rationals 12/1, 34/1, 5678/100


def _base_jpeg() -> bytes:
    buf = io.BytesIO()
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def _segment(marker: int, body: bytes) -> bytes:
    return struct.pack(">BBH", 0xFF, marker, len(body) + 2) + body


def _gps_exif_tiff() -> bytes:
    """Big-endian TIFF: IFD0 = {GPSInfo pointer}; GPS IFD = {LatitudeRef 'N', Latitude}."""
    ifd0_at = 8
    ifd0 = struct.pack(">H", 1) + struct.pack(">HHII", 0x8825, 4, 1, 0) + struct.pack(">I", 0)
    gps_at = ifd0_at + len(ifd0)
    gps_len = 2 + 2 * 12 + 4
    rationals_at = gps_at + gps_len
    gps = struct.pack(">H", 2)
    gps += struct.pack(">HHI", 1, 2, 2) + b"N\0\0\0"  # GPSLatitudeRef, ASCII, inline
    gps += struct.pack(">HHII", 2, 5, 3, rationals_at)  # GPSLatitude, 3 RATIONAL
    gps += struct.pack(">I", 0)
    rationals = struct.pack(">6I", LAT[0], 1, LAT[1], 1, LAT[2], 100)
    ifd0 = struct.pack(">H", 1) + struct.pack(">HHII", 0x8825, 4, 1, gps_at) + struct.pack(">I", 0)
    return b"MM\x00*" + struct.pack(">I", ifd0_at) + ifd0 + gps + rationals


def _iptc_app13() -> bytes:
    record = b"\x1c\x02\x05" + struct.pack(">H", len(SECRET)) + SECRET.encode()
    if len(record) % 2:
        record += b"\0"
    resource = b"8BIM" + struct.pack(">H", 0x0404) + b"\0\0" + struct.pack(">I", len(record))
    return b"Photoshop 3.0\0" + resource + record


_XMP = (
    b"http://ns.adobe.com/xap/1.0/\0"
    b"<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF "
    b"xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/></x:xmpmeta>"
)


def hand_built_jpeg(
    *, gps: bool = False, xmp: bool = False, iptc: bool = False, com: bool = False
) -> bytes:
    base = _base_jpeg()
    segs = b""
    if gps:
        segs += _segment(0xE1, b"Exif\0\0" + _gps_exif_tiff())
    if xmp:
        segs += _segment(0xE1, _XMP)
    if iptc:
        segs += _segment(0xED, _iptc_app13())
    if com:
        segs += _segment(0xFE, SECRET.encode())
    return base[:2] + segs + base[2:]


def _assert_no_values(text: str) -> None:
    for needle in (SECRET, "56.78", "5678", "12.0, 34.0", "[12, 34"):
        assert needle not in text


def test_oracle_jpeg_really_holds_the_gps_block() -> None:
    """Sanity of the oracle: Pillow reads back the coordinates we wrote."""
    im = Image.open(io.BytesIO(hand_built_jpeg(gps=True)))
    gps = im.getexif().get_ifd(0x8825)
    assert gps[1] == "N"
    assert [float(v) for v in gps[2]] == [12.0, 34.0, 56.78]


def test_clean_file_reports_nothing() -> None:
    got = load_image(_base_jpeg())
    assert got.metadata_present == frozenset()
    assert not got.gps_present
    assert got.identifying_metadata == frozenset()


@pytest.mark.parametrize(
    ("kw", "kinds"),
    [
        ({"gps": True}, {"exif", "gps"}),
        ({"xmp": True}, {"xmp"}),
        ({"iptc": True}, {"iptc"}),
        ({"com": True}, {"comment"}),
        (
            {"gps": True, "xmp": True, "iptc": True, "com": True},
            {"exif", "gps", "xmp", "iptc", "comment"},
        ),
    ],
)
def test_hand_built_jpeg_blocks_are_reported(kw: dict[str, bool], kinds: set[str]) -> None:
    got = load_image(hand_built_jpeg(**kw))
    assert got.metadata_present == kinds
    assert got.gps_present == ("gps" in kinds)
    d = got.to_dict()
    assert d["metadata_present"] == sorted(kinds)
    assert d["gps_present"] == ("gps" in kinds)
    _assert_no_values(json.dumps(d))
    _assert_no_values(repr(got.warnings))


def test_exif_identifying_tags_written_by_pillow() -> None:
    exif = Image.Exif()
    exif[0x010F] = "Maker"  # Make
    exif[0x0132] = "2026:01:01 00:00:00"  # DateTime
    exif[0x013B] = SECRET  # Artist
    # Assigned as a dict: Pillow 11.0 does not serialise a sub-IFD created with get_ifd().
    exif[0x8769] = {
        0xA431: SECRET,  # BodySerialNumber
        0xA420: SECRET,  # ImageUniqueID
        0x927C: SECRET.encode(),  # MakerNote
    }
    buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(buf, format="JPEG", exif=exif.tobytes())
    got = load_image(buf.getvalue())
    assert got.metadata_present == {
        "exif",
        "device",
        "datetime",
        "owner",
        "serial_number",
        "unique_id",
        "maker_notes",
    }
    assert not got.gps_present
    assert got.identifying_metadata == {"owner", "serial_number", "unique_id", "maker_notes"}
    _assert_no_values(json.dumps(got.to_dict()))


def test_png_text_chunk_and_icc_are_reported() -> None:
    from .icc_builder import linear_srgb_profile

    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", SECRET)
    buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(
        buf, format="PNG", pnginfo=info, icc_profile=linear_srgb_profile()
    )
    got = load_image(buf.getvalue())
    assert got.metadata_present == {"comment", "icc"}
    _assert_no_values(json.dumps(got.to_dict()))


def test_tiff_baseline_owner_tag_is_reported() -> None:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(
        buf, format="TIFF", tiffinfo={0x013B: SECRET}
    )
    got = load_image(buf.getvalue())
    assert "owner" in got.metadata_present
    assert not got.gps_present


def test_kinds_are_a_closed_vocabulary() -> None:
    assert IDENTIFYING_METADATA <= METADATA_KINDS
    got = load_image(hand_built_jpeg(gps=True, xmp=True, iptc=True, com=True))
    assert got.metadata_present <= METADATA_KINDS


def test_visual_context_reports_flags_and_a_finding_but_no_values() -> None:
    ctx = aik.analyze(hand_built_jpeg(gps=True, com=True))
    d = ctx.to_dict()
    assert validate_context(d) == []
    src = d["image"]["source"]
    assert src["gps_present"] is True
    assert src["metadata_present"] == ["comment", "exif", "gps"]
    codes = [f["code"] for f in d["findings"]]
    assert codes.count("input.identifying_metadata") == 1
    _assert_no_values(ctx.to_json())
    _assert_no_values(ctx.summary())


def test_visual_context_of_a_clean_file_has_no_privacy_finding() -> None:
    d = aik.analyze(_base_jpeg()).to_dict()
    assert d["image"]["source"]["gps_present"] is False
    assert "input.identifying_metadata" not in [f["code"] for f in d["findings"]]
