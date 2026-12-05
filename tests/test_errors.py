"""Error contract (CORE-01): stable codes, uniform limit fields, pickle round-trip."""

from __future__ import annotations

import io
import pickle
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

import aiimagekit
from aiimagekit.core import (
    ERROR_CODES,
    AIImageKitError,
    ImageLoadError,
    ImageTooLargeError,
    InvalidParameterError,
    LoadLimits,
    ResourceLimitError,
)
from aiimagekit.io import load_image


def _all_subclasses(cls: type) -> set[type]:
    out = set()
    for sub in cls.__subclasses__():
        out |= {sub} | _all_subclasses(sub)
    return out


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_every_library_error_has_a_unique_registered_code() -> None:
    classes = {AIImageKitError} | {
        c for c in _all_subclasses(AIImageKitError) if c.__module__.startswith("aiimagekit")
    }
    codes = [c.code for c in classes]
    assert len(codes) == len(set(codes))
    assert set(ERROR_CODES) == set(codes)
    for code, cls in ERROR_CODES.items():
        assert cls.code == code
        assert code == "error" or "." in code


def test_error_registry_is_exported_from_the_top_level_package() -> None:
    assert "ERROR_CODES" in aiimagekit.__all__
    assert "ResourceLimitError" in aiimagekit.__all__
    assert aiimagekit.ERROR_CODES is ERROR_CODES
    assert aiimagekit.ResourceLimitError is ResourceLimitError
    assert aiimagekit.ERROR_CODES["limit.exceeded"] is aiimagekit.ResourceLimitError
    assert aiimagekit.ERROR_CODES["limit.image_too_large"] is aiimagekit.ImageTooLargeError
    # every top-level error class is reachable through the registry
    exported = [getattr(aiimagekit, n) for n in aiimagekit.__all__]
    top_level_errors = {
        c for c in exported if isinstance(c, type) and issubclass(c, AIImageKitError)
    }
    assert top_level_errors <= set(ERROR_CODES.values())


def test_too_large_is_both_a_load_error_and_a_limit_error() -> None:
    assert issubclass(ImageTooLargeError, ImageLoadError)
    assert issubclass(ImageTooLargeError, ResourceLimitError)
    assert aiimagekit.ResourceLimitError is ResourceLimitError


@pytest.mark.parametrize(
    "exc",
    [
        ImageLoadError("bad"),
        InvalidParameterError("x must be positive"),
        ImageTooLargeError(
            "too big", limit_name="max_pixels", limit_value=10, observed_value=11, unit="px"
        ),
        ResourceLimitError("frames", limit_name="max_frames", limit_value=3, observed_value=None),
    ],
)
def test_errors_survive_pickle(exc: AIImageKitError) -> None:
    back = pickle.loads(pickle.dumps(exc))
    assert type(back) is type(exc)
    assert str(back) == str(exc)
    assert back.__dict__ == exc.__dict__


@pytest.mark.parametrize(
    ("limits", "name", "limit", "observed", "unit"),
    [
        (LoadLimits(max_width=39), "max_width", 39, 40, "px"),
        (LoadLimits(max_height=19), "max_height", 19, 20, "px"),
        (LoadLimits(max_pixels=799), "max_pixels", 799, 800, "px"),
    ],
)
def test_loader_limit_errors_carry_uniform_fields(
    limits: LoadLimits, name: str, limit: int, observed: int, unit: str
) -> None:
    with pytest.raises(ImageTooLargeError) as info:
        load_image(_png(40, 20), limits)
    e = info.value
    assert (e.limit_name, e.limit_value, e.observed_value, e.unit) == (name, limit, observed, unit)
    assert e.code == "limit.image_too_large"


def test_byte_limit_fields() -> None:
    data = _png(40, 20)
    with pytest.raises(ImageTooLargeError) as info:
        load_image(data, LoadLimits(max_bytes=len(data) - 1))
    assert info.value.limit_name == "max_bytes"
    assert info.value.limit_value == len(data) - 1
    assert info.value.unit == "bytes"


def test_header_bomb_fields() -> None:
    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + crc

    ihdr = struct.pack(">IIBBBBB", 100_000, 100_000, 8, 2, 0, 0, 0)
    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")
    big = LoadLimits(max_width=200_000, max_height=200_000)
    with pytest.raises(ImageTooLargeError) as info:
        load_image(bomb, big)
    # Pillow's decoder guard fires inside open(), before the library's header check.
    assert info.value.limit_name == "decoder_max_pixels"
    assert info.value.limit_value == Image.MAX_IMAGE_PIXELS
    with pytest.raises(ImageTooLargeError) as info:
        load_image(_png(40, 20), LoadLimits(max_pixels=799))
    assert info.value.observed_value == 800
