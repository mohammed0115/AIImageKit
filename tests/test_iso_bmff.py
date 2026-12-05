"""ISO-BMFF sniffing (HEIF / AVIF brands only) and the HEIF / AVIF refusal (D-041).

Oracles: hand-built ``ftyp`` boxes (ISO/IEC 14496-12 layout: size, "ftyp", major brand,
minor version, compatible brands) and, when the decoders are installed, real files.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, features

from aiimagekit.core import (
    DEFAULT_FORMATS,
    UNSUPPORTED_FORMATS,
    InvalidParameterError,
    LoadLimits,
    UnsupportedFormatError,
)
from aiimagekit.io import load_image, sniff_format


def _ftyp(major: bytes, *compatible: bytes, pad: int = 32) -> bytes:
    body = major + b"\0\0\0\0" + b"".join(compatible)
    return (8 + len(body)).to_bytes(4, "big") + b"ftyp" + body + b"\0" * pad


@pytest.mark.parametrize(
    "brand", [b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs"]
)
def test_hevc_image_major_brands_are_heif(brand: bytes) -> None:
    assert sniff_format(_ftyp(brand)) == "HEIF"
    assert sniff_format(_ftyp(brand, b"mif1", b"heic")) == "HEIF"


@pytest.mark.parametrize("brand", [b"mif1", b"msf1"])
def test_generic_image_brands_are_heif(brand: bytes) -> None:
    assert sniff_format(_ftyp(brand)) == "HEIF"
    assert sniff_format(_ftyp(b"isom", brand)) == "HEIF"


@pytest.mark.parametrize("brand", [b"avif", b"avis"])
def test_avif_brands(brand: bytes) -> None:
    assert sniff_format(_ftyp(brand, b"mif1", b"miaf")) == "AVIF"
    # A generic major brand with avif among the compatible brands is AVIF, not HEIF.
    assert sniff_format(_ftyp(b"mif1", b"miaf", brand)) == "AVIF"


@pytest.mark.parametrize("brand", [b"isom", b"mp42", b"qt  ", b"3gp4", b"crx ", b"M4V "])
def test_other_iso_bmff_files_are_not_heif(brand: bytes) -> None:
    assert sniff_format(_ftyp(brand)) is None
    assert sniff_format(_ftyp(brand, b"isom", b"iso2", b"avc1", b"mp41")) is None
    with pytest.raises(UnsupportedFormatError, match="unrecognised"):
        load_image(_ftyp(brand, b"isom", b"mp41"))


def test_compatible_brands_are_read_only_inside_the_box() -> None:
    # "heic" right after an mp4 ftyp box (in the next box) must not count.
    data = _ftyp(b"mp42", b"isom", pad=0) + b"\0\0\0\x10free" + b"heic" + b"\0" * 4
    assert sniff_format(data) is None


def test_long_brand_lists_are_sniffed() -> None:
    many = [b"xx%02d" % i for i in range(40)]  # 160 bytes of other brands first
    data = _ftyp(b"isom", *many, b"heic")
    assert len(data) > 64
    assert sniff_format(data) == "HEIF"
    with pytest.raises(UnsupportedFormatError, match="HEIF"):
        load_image(data)


@pytest.mark.parametrize("fmt", sorted(UNSUPPORTED_FORMATS))
def test_heif_and_avif_cannot_be_allowed(fmt: str) -> None:
    with pytest.raises(InvalidParameterError, match=fmt):
        LoadLimits(allowed_formats=DEFAULT_FORMATS | {fmt})


@pytest.mark.parametrize(("major", "fmt"), [(b"heic", "HEIF"), (b"avif", "AVIF")])
def test_heif_and_avif_are_refused_by_name(major: bytes, fmt: str) -> None:
    with pytest.raises(UnsupportedFormatError, match=f"{fmt} is not supported"):
        load_image(_ftyp(major, b"mif1"))


def _rgb() -> Image.Image:
    arr = np.zeros((32, 48, 3), np.uint8)
    arr[:, :24] = (200, 30, 30)
    return Image.fromarray(arr, "RGB")


def test_heif_is_refused_even_with_a_registered_decoder() -> None:
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    buf = io.BytesIO()
    try:
        _rgb().save(buf, format="HEIF")
    except (KeyError, OSError) as exc:  # no HEVC encoder in this build
        pytest.skip(f"cannot encode HEIF here: {exc}")
    data = buf.getvalue()
    assert Image.open(io.BytesIO(data)).size == (48, 32)  # the plugin can decode it
    assert sniff_format(data) == "HEIF"
    with pytest.raises(UnsupportedFormatError, match="HEIF is not supported"):
        load_image(data)


def test_avif_is_refused_even_when_pillow_can_decode_it() -> None:
    if "avif" not in features.modules or not features.check_module("avif"):
        pytest.skip("this Pillow build has no AVIF codec")
    buf = io.BytesIO()
    _rgb().save(buf, format="AVIF")
    data = buf.getvalue()
    assert Image.open(io.BytesIO(data)).size == (48, 32)
    assert sniff_format(data) == "AVIF"
    with pytest.raises(UnsupportedFormatError, match="AVIF is not supported"):
        load_image(data)
