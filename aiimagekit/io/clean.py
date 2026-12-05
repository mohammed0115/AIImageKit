"""Write a clean copy of an image: upright pixels, colour profile kept, metadata dropped.

The copy is re-encoded from the decoded pixels (``load_image`` with all its limits), so no
block of the original file is carried over: EXIF (and with it GPS, device, date, owner,
serial numbers, maker notes), XMP, IPTC, comments and PNG text chunks are all gone, every
kind in ``IDENTIFYING_METADATA`` included. The EXIF orientation is applied to the pixels, so
the copy is upright without an orientation tag. An embedded RGB ICC profile is kept with the
unconverted pixels (``keep_icc=True``); any other profile (CMYK, gray) is converted to sRGB
and not embedded. Like ``load_image``, the copy is 8-bit RGB, alpha is dropped and only the
first frame is kept.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from PIL import Image, ImageCms

from ..core.exceptions import ImageLoadError, InvalidParameterError
from ..core.limits import LoadLimits
from .loader import LoadedImage, Source, decode_checked, read_bounded

#: Formats ``save_clean`` can write, and the file suffixes that select them.
CLEAN_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "TIFF"})
_SUFFIXES = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}
_ALIASES = {"JPG": "JPEG", "TIF": "TIFF"}
#: Source modes whose pixels match an RGB ICC profile without conversion.
_RGB_MODES = frozenset({"RGB", "RGBA", "RGBX", "RGBa", "P", "PA"})

Destination = str | os.PathLike[str] | BinaryIO


@dataclass(frozen=True)
class CleanImage:
    """What ``save_clean`` / ``strip_metadata`` wrote. Kinds are names only, never values."""

    format: str
    size: tuple[int, int]  # (width, height) of the upright copy
    exif_orientation: int  # orientation of the source (applied to the pixels when != 1)
    icc_kept: bool  # the source's ICC profile is embedded, pixels unconverted
    converted_to_srgb: bool  # pixels were converted to sRGB (no profile embedded)
    removed: frozenset[str]  # metadata kinds of the source that the copy does not carry
    warnings: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "size": list(self.size),
            "exif_orientation": self.exif_orientation,
            "icc_kept": self.icc_kept,
            "converted_to_srgb": self.converted_to_srgb,
            "removed": sorted(self.removed),
            "warnings": list(self.warnings),
        }


def _icc_is_rgb(icc: bytes) -> bool:
    try:
        space = ImageCms.ImageCmsProfile(io.BytesIO(icc)).profile.xcolor_space
    except (ImageCms.PyCMSError, OSError, AttributeError):
        return False
    return str(space).strip() == "RGB"


def _pick_format(fmt: str | None, dest: Destination | None, source_format: str) -> str:
    if fmt is not None:
        name = _ALIASES.get(fmt.upper(), fmt.upper())
    elif isinstance(dest, str | os.PathLike) and Path(dest).suffix.lower() in _SUFFIXES:
        name = _SUFFIXES[Path(dest).suffix.lower()]
    else:
        name = source_format
    if name not in CLEAN_FORMATS:
        raise InvalidParameterError(
            f"cannot write {name}: choose one of {', '.join(sorted(CLEAN_FORMATS))}"
        )
    return name


def _encode(
    data: bytes,
    lim: LoadLimits,
    fmt: str | None,
    dest: Destination | None,
    keep_icc: bool,
    quality: int,
) -> tuple[bytes, CleanImage]:
    if not 1 <= quality <= 100:
        raise InvalidParameterError("quality must be in [1, 100]")
    loaded, icc = decode_checked(data, lim, convert_to_srgb=False)
    keep = keep_icc and icc is not None and loaded.source_mode in _RGB_MODES and _icc_is_rgb(icc)
    notes: list[str] = []
    converted = False
    if icc is not None and not keep:
        # Re-decode with the profile applied: the pixels must not stay in an unnamed space.
        loaded, _ = decode_checked(data, lim, convert_to_srgb=True)
        converted = loaded.converted_to_srgb
        if keep_icc:
            notes.append("ICC profile is not an RGB profile: pixels converted to sRGB instead")
    name = _pick_format(fmt, dest, loaded.source_format)
    img = Image.fromarray(loaded.rgb, "RGB")  # a fresh image: no info block is inherited
    opts: dict[str, Any] = {}
    if keep and icc is not None:
        opts["icc_profile"] = icc
    if name == "JPEG":
        opts["quality"] = quality
    elif name == "WEBP":
        opts["lossless"] = True
    buf = io.BytesIO()
    try:
        img.save(buf, format=name, **opts)
    except (OSError, ValueError, KeyError) as exc:
        raise ImageLoadError(f"cannot encode {name}: {exc}") from exc
    kept = frozenset({"icc"}) if keep else frozenset()
    return buf.getvalue(), CleanImage(
        format=name,
        size=loaded.size,
        exif_orientation=loaded.exif_orientation,
        icc_kept=keep,
        converted_to_srgb=converted,
        removed=loaded.metadata_present - kept,
        warnings=tuple(notes) + _decode_notes(loaded),
    )


_ICC_IGNORED = "embedded ICC profile ignored (convert_to_srgb=False)"


def _decode_notes(loaded: LoadedImage) -> tuple[str, ...]:
    # The profile is embedded in the copy, not ignored: drop the loader's note about it.
    return tuple(w for w in loaded.warnings if w != _ICC_IGNORED)


def save_clean(
    source: Source,
    dest: Destination,
    *,
    format: str | None = None,
    limits: LoadLimits | None = None,
    keep_icc: bool = True,
    quality: int = 95,
) -> CleanImage:
    """Write an upright copy of ``source`` to ``dest`` (path or binary stream) without
    metadata. The format is ``format``, else the path suffix, else the source format
    (JPEG, PNG, WEBP or TIFF). ``quality`` applies to JPEG; WEBP is written lossless.
    The source is loaded with ``limits`` exactly like ``load_image``.
    """
    lim = limits or LoadLimits()
    out, rec = _encode(read_bounded(source, lim), lim, format, dest, keep_icc, quality)
    if isinstance(dest, str | os.PathLike):
        try:
            Path(dest).write_bytes(out)
        except OSError as exc:
            raise ImageLoadError(f"cannot write {Path(dest).name}: {exc.strerror}") from exc
    else:
        dest.write(out)
    return rec


def strip_metadata(
    source: Source,
    *,
    format: str | None = None,
    limits: LoadLimits | None = None,
    keep_icc: bool = True,
    quality: int = 95,
) -> bytes:
    """``save_clean`` to bytes: the encoded clean copy (format defaults to the source's)."""
    lim = limits or LoadLimits()
    out, _rec = _encode(read_bounded(source, lim), lim, format, None, keep_icc, quality)
    return out
