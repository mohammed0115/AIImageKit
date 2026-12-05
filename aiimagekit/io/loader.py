"""Safe image loading: allow-list, size/pixel limits, decompression bombs, EXIF, ICC.

Order of checks (each one before any expensive work):

1. byte size (``os.stat`` for paths, bounded read for streams);
2. format sniffed from magic bytes, compared to the allow-list (no Pillow plugin sees a
   format that is not allowed);
3. header dimensions and pixel count (decompression-bomb guard) before pixels are decoded;
4. decode (truncated / corrupt files raise ``ImageLoadError``);
5. EXIF orientation applied, embedded ICC profile converted to sRGB, alpha dropped,
   16-bit reduced to 8-bit; every such step is recorded in ``LoadedImage``.
"""

from __future__ import annotations

import io
import os
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, ImageCms, UnidentifiedImageError

from ..core.exceptions import ImageLoadError, ImageTooLargeError, UnsupportedFormatError
from ..core.limits import UNSUPPORTED_FORMATS, LoadLimits
from ..core.types import BGRImage, RGBImage

Source = str | os.PathLike[str] | bytes | bytearray | BinaryIO

_EXIF_ORIENTATION = 0x0112

# Signatures of formats we recognise (allowed or not), so a refusal can name the format.
_SIGNATURES: tuple[tuple[int, bytes, str], ...] = (
    (0, b"\xff\xd8\xff", "JPEG"),
    (0, b"\x89PNG\r\n\x1a\n", "PNG"),
    (0, b"II*\x00", "TIFF"),
    (0, b"MM\x00*", "TIFF"),
    (0, b"BM", "BMP"),
    (0, b"GIF87a", "GIF"),
    (0, b"GIF89a", "GIF"),
    (0, b"%PDF", "PDF"),
    (0, b"8BPS", "PSD"),
    (0, b"\x00\x00\x01\x00", "ICO"),
)


# ISO base media file format (ISO/IEC 14496-12) brands of still-image files. HEIF
# (ISO/IEC 23008-12): HEVC image brands, and the codec-neutral image/sequence brands
# mif1/msf1. AVIF (AV1 Image File Format): avif/avis. Anything else in an ``ftyp`` box
# (isom, mp42, "qt  ", 3gp4, "crx " camera raw, ...) is not an image format we name.
_HEIF_HEVC_BRANDS = frozenset(
    {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs"}
)
_HEIF_GENERIC_BRANDS = frozenset({b"mif1", b"msf1"})
_AVIF_BRANDS = frozenset({b"avif", b"avis"})

#: Bytes ``load_image`` passes to ``sniff_format`` (enough for an ``ftyp`` box's brand list).
SNIFF_BYTES = 512


def _iso_bmff_format(data: bytes) -> str | None:
    """HEIF / AVIF from an ``ftyp`` box at offset 0, or None for other ISO-BMFF files.

    The major brand decides when it is a specific image brand; otherwise (a generic major
    brand such as mif1, or a video brand) the compatible brands are read, within the box.
    """
    major = data[8:12]
    if major in _AVIF_BRANDS:
        return "AVIF"
    if major in _HEIF_HEVC_BRANDS:
        return "HEIF"
    size = int.from_bytes(data[:4], "big")
    end = min(size, len(data)) if size >= 16 else len(data)
    compatible = {data[i : i + 4] for i in range(16, end - 3, 4)}
    if compatible & _AVIF_BRANDS:
        return "AVIF"
    if major in _HEIF_GENERIC_BRANDS or compatible & (_HEIF_HEVC_BRANDS | _HEIF_GENERIC_BRANDS):
        return "HEIF"
    return None


def sniff_format(data: bytes) -> str | None:
    """Format name from the first bytes, or None when unrecognised.

    ISO-BMFF files (``ftyp`` box) are named HEIF or AVIF only for still-image brands;
    MP4, QuickTime, 3GP or camera-raw containers are unrecognised (None).
    """
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return _iso_bmff_format(data)
    for offset, magic, name in _SIGNATURES:
        if data[offset : offset + len(magic)] == magic:
            return name
    return None


@dataclass(frozen=True)
class LoadedImage:
    """A decoded image (uint8 BGR) plus a record of everything done to it on the way in.

    Multi-frame files (TIFF pages, animated WebP/PNG): ``n_frames`` is the frame count
    (bounded by ``LoadLimits.max_frames``) and only frame 0, the first, is decoded and
    analysed (``frame_index``).
    """

    bgr: BGRImage
    source_format: str
    source_mode: str
    original_size: tuple[int, int]  # (width, height) as stored, before EXIF rotation
    exif_orientation: int  # 1..8, 1 = as stored
    orientation_applied: bool
    icc_profile_present: bool
    icc_profile_description: str | None
    converted_to_srgb: bool
    n_frames: int
    warnings: tuple[str, ...] = field(default=())
    frame_index: int = 0
    #: Kinds of metadata present (see ``METADATA_KINDS``); names only, values are never read
    #: into the result. Raw EXIF/XMP/IPTC is not part of the contract.
    metadata_present: frozenset[str] = field(default=frozenset())
    #: The file carries a GPS block. Coordinates are never returned.
    gps_present: bool = False

    @property
    def identifying_metadata(self) -> frozenset[str]:
        """Present kinds that can identify a person, place or device (``IDENTIFYING_METADATA``)."""
        return self.metadata_present & IDENTIFYING_METADATA

    @property
    def rgb(self) -> RGBImage:
        """A new contiguous uint8 H x W x 3 array in R, G, B order (``bgr`` is not shared)."""
        out: RGBImage = np.ascontiguousarray(self.bgr[:, :, ::-1])
        return out

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the decoded, upright image."""
        return int(self.bgr.shape[1]), int(self.bgr.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "source_mode": self.source_mode,
            "original_size": list(self.original_size),
            "size": list(self.size),
            "exif_orientation": self.exif_orientation,
            "orientation_applied": self.orientation_applied,
            "icc_profile_present": self.icc_profile_present,
            "icc_profile_description": self.icc_profile_description,
            "converted_to_srgb": self.converted_to_srgb,
            "n_frames": self.n_frames,
            "frame_index": self.frame_index,
            "metadata_present": sorted(self.metadata_present),
            "gps_present": self.gps_present,
            "warnings": list(self.warnings),
        }


# ---- metadata presence (privacy): names of kinds only, never values -------------------------

_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825
#: IFD0 tag -> kind.
_IFD0_KINDS: dict[int, str] = {
    0x010F: "device",  # Make
    0x0110: "device",  # Model
    0x0132: "datetime",  # DateTime
    0x013B: "owner",  # Artist
    0x8298: "owner",  # Copyright
    0x010E: "description",  # ImageDescription
    0x9C9B: "description",  # XPTitle
    0x9C9C: "description",  # XPComment
    0x9C9D: "owner",  # XPAuthor
    0x9C9E: "description",  # XPKeywords
    0x9C9F: "description",  # XPSubject
}
#: Exif sub-IFD tag -> kind.
_EXIF_IFD_KINDS: dict[int, str] = {
    0x9003: "datetime",  # DateTimeOriginal
    0x9004: "datetime",  # DateTimeDigitized
    0x9286: "description",  # UserComment
    0x927C: "maker_notes",  # MakerNote
    0xA420: "unique_id",  # ImageUniqueID
    0xA430: "owner",  # CameraOwnerName
    0xA431: "serial_number",  # BodySerialNumber
    0xA433: "device",  # LensMake
    0xA434: "device",  # LensModel
    0xA435: "serial_number",  # LensSerialNumber
}
#: Every kind ``LoadedImage.metadata_present`` can contain.
METADATA_KINDS: frozenset[str] = frozenset(
    {"exif", "gps", "xmp", "iptc", "icc", "comment"}
    | set(_IFD0_KINDS.values())
    | set(_EXIF_IFD_KINDS.values())
)
#: Kinds that can identify a person, place or device instance (raised as a finding).
IDENTIFYING_METADATA: frozenset[str] = frozenset(
    {
        "gps",
        "owner",
        "serial_number",
        "unique_id",
        "maker_notes",
        "description",
        "comment",
        "xmp",
        "iptc",
    }
)
_PNG_NON_TEXT_STR_KEYS = frozenset({"XML:com.adobe.xmp", "Raw profile type exif"})


def _metadata_presence(img: Image.Image, notes: list[str]) -> frozenset[str]:
    """Which metadata kinds the file carries. Reads tag *presence* only; no value is kept."""
    kinds: set[str] = set()
    info = img.info
    tags = getattr(img, "tag_v2", None)
    if info.get("icc_profile"):
        kinds.add("icc")
    if info.get("exif") or "Raw profile type exif" in info:
        kinds.add("exif")
    try:
        exif = img.getexif()
        for tag, kind in _IFD0_KINDS.items():
            if tag in exif:
                kinds.add(kind)
        if _EXIF_IFD in exif:
            kinds.add("exif")
            sub = exif.get_ifd(_EXIF_IFD)
            kinds |= {kind for tag, kind in _EXIF_IFD_KINDS.items() if tag in sub}
        if _GPS_IFD in exif or exif.get_ifd(_GPS_IFD):
            kinds |= {"exif", "gps"}
    except (OSError, ValueError, SyntaxError, TypeError, KeyError, struct.error):
        kinds.add("exif")
        notes.append("EXIF block partly unreadable: metadata presence may be incomplete")
    if info.get("xmp") or "XML:com.adobe.xmp" in info or (tags is not None and 700 in tags):
        kinds.add("xmp")
    photoshop = info.get("photoshop")
    if (isinstance(photoshop, dict) and 0x0404 in photoshop) or (
        tags is not None and 33723 in tags
    ):
        kinds.add("iptc")
    if info.get("comment"):
        kinds.add("comment")
    if img.format == "PNG" and any(
        isinstance(v, str) and k not in _PNG_NON_TEXT_STR_KEYS for k, v in info.items()
    ):
        kinds.add("comment")  # tEXt / zTXt / iTXt chunks
    return frozenset(kinds)


def read_bounded(source: Source, limits: LoadLimits) -> bytes:
    """All bytes of ``source``, refusing more than ``limits.max_bytes``."""
    if isinstance(source, bytes | bytearray):
        data = bytes(source)
    elif isinstance(source, str | os.PathLike):
        path = Path(source)
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ImageLoadError(f"cannot read {path.name}: {exc.strerror}") from exc
        if size > limits.max_bytes:
            raise _too_large(f"file is {size} bytes", "max_bytes", limits.max_bytes, size, "bytes")
        with path.open("rb") as fh:
            data = fh.read(limits.max_bytes + 1)
    else:
        data = source.read(limits.max_bytes + 1)
    if len(data) > limits.max_bytes:
        raise _too_large("input too large", "max_bytes", limits.max_bytes, None, "bytes")
    if not data:
        raise ImageLoadError("input is empty")
    return data


_T = Image.Transpose
#: EXIF orientation -> transform that brings the stored raster upright (EXIF 2.32, 4.6.4).
_DO: dict[int, Image.Transpose] = {
    2: _T.FLIP_LEFT_RIGHT,
    3: _T.ROTATE_180,
    4: _T.FLIP_TOP_BOTTOM,
    5: _T.TRANSPOSE,
    6: _T.ROTATE_270,
    7: _T.TRANSVERSE,
    8: _T.ROTATE_90,
}
#: Inverse transforms (every mirror and 180 deg is its own inverse; 90 and 270 swap).
_UNDO: dict[int, Image.Transpose] = {**_DO, 6: _T.ROTATE_90, 8: _T.ROTATE_270}


def _read_orientation(img: Image.Image, notes: list[str]) -> int:
    try:
        orientation = int(img.getexif().get(_EXIF_ORIENTATION, 1))
    except (OSError, ValueError, SyntaxError, TypeError):
        notes.append("EXIF block unreadable: orientation assumed upright")
        return 1
    if orientation not in range(1, 9):
        notes.append(f"invalid EXIF orientation {orientation}: ignored")
        return 1
    return orientation


#: Formats whose frame count Pillow finds by walking every frame (TIFF IFD chain, GIF blocks).
_WALKED_FRAME_FORMATS = frozenset({"TIFF", "GIF"})


def _count_frames(img: Image.Image, max_frames: int) -> int:
    """Frame count, refusing more than ``max_frames`` without walking past the limit."""
    if img.format in _WALKED_FRAME_FORMATS:
        # Step one frame at a time (each seek reads one more IFD/block) and stop at the limit.
        # Pillow's n_frames would walk the whole chain, and after seeking past the end it
        # can report the requested index + 1 as the count.
        n = 1
        try:
            while True:
                img.seek(n)
                n += 1
                if n > max_frames:
                    raise _too_large(
                        f"more than {max_frames} frames", "max_frames", max_frames, None, "frames"
                    )
        except EOFError:
            img.seek(0)
        return n
    n = int(getattr(img, "n_frames", 1))
    if n > max_frames:
        raise _too_large(f"{n} frames", "max_frames", max_frames, n, "frames")
    return n


def _stored_size(img: Image.Image) -> tuple[int, int]:
    """(width, height) as stored. Pillow's TIFF plugin reports the size *after* orientation."""
    tags = getattr(img, "tag_v2", None)
    if tags is not None and 256 in tags and 257 in tags:
        return int(tags[256]), int(tags[257])
    return img.width, img.height


def _orientation_after_load(img: Image.Image) -> int:
    """Orientation tag still present after decoding (1 when the decoder applied and removed it)."""
    try:
        return int(img.getexif().get(_EXIF_ORIENTATION, 1))
    except (OSError, ValueError, SyntaxError, TypeError):
        return 1


def _too_large(
    what: str,
    limit_name: str,
    limit_value: int,
    observed: int | None = None,
    unit: str = "",
) -> ImageTooLargeError:
    return ImageTooLargeError(
        f"{what} exceeds {limit_name}={limit_value}",
        limit_name=limit_name,
        limit_value=limit_value,
        observed_value=observed,
        unit=unit,
    )


def _check_dimensions(width: int, height: int, limits: LoadLimits) -> None:
    if width <= 0 or height <= 0:
        raise ImageLoadError(f"invalid dimensions {width}x{height}")
    if width > limits.max_width:
        raise _too_large(f"width {width}", "max_width", limits.max_width, width, "px")
    if height > limits.max_height:
        raise _too_large(f"height {height}", "max_height", limits.max_height, height, "px")
    if width * height > limits.max_pixels:
        raise _too_large(
            f"{width * height} pixels (decompression-bomb guard)",
            "max_pixels",
            limits.max_pixels,
            width * height,
            "px",
        )


def _profile_description(profile: ImageCms.ImageCmsProfile) -> str | None:
    try:
        text = ImageCms.getProfileDescription(profile)
    except ImageCms.PyCMSError:
        return None
    return text.strip() or None


def _to_rgb_8bit(img: Image.Image, notes: list[str]) -> Image.Image:
    """Any Pillow mode → 8-bit RGB (alpha dropped, 16-bit scaled, palette expanded)."""
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        top = 65535.0 if img.mode.startswith("I;16") or float(np.max(arr)) > 255 else 255.0
        notes.append(f"{img.mode} reduced to 8 bits per channel")
        gray8 = np.clip(np.round(arr * (255.0 / top)), 0, 255).astype(np.uint8)
        return Image.fromarray(gray8, mode="L").convert("RGB")
    if img.mode == "F":
        raise UnsupportedFormatError("floating-point images are not supported")
    if "A" in img.getbands() or (img.mode == "P" and "transparency" in img.info):
        notes.append("alpha channel dropped (pixels kept as stored, not composited)")
    return img.convert("RGB")


def _convert_icc(
    img: Image.Image, icc: bytes, notes: list[str]
) -> tuple[Image.Image, str | None, bool]:
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    except (ImageCms.PyCMSError, OSError):
        notes.append("embedded ICC profile unreadable: pixels assumed sRGB")
        return img, None, False
    desc = _profile_description(src)
    try:
        dst = ImageCms.createProfile("sRGB")
        out = ImageCms.profileToProfile(
            img,
            src,
            dst,
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            outputMode="RGB",
        )
    except (ImageCms.PyCMSError, OSError, ValueError):
        notes.append(f"ICC profile {desc!r} could not be applied: pixels assumed sRGB")
        return img, desc, False
    if out is None:  # pragma: no cover - only with inPlace=True
        return img, desc, False
    return out, desc, True


def load_image(
    source: Source,
    limits: LoadLimits | None = None,
    *,
    apply_exif_orientation: bool = True,
    convert_to_srgb: bool = True,
) -> LoadedImage:
    """Decode ``source`` (path, bytes or binary stream) safely into uint8 BGR.

    Raises ``UnsupportedFormatError``, ``ImageTooLargeError`` or ``ImageLoadError``; never
    a bare Pillow/OpenCV error.
    """
    lim = limits or LoadLimits()
    loaded, _icc = decode_checked(
        read_bounded(source, lim),
        lim,
        apply_exif_orientation=apply_exif_orientation,
        convert_to_srgb=convert_to_srgb,
    )
    return loaded


def decode_checked(
    data: bytes,
    lim: LoadLimits,
    *,
    apply_exif_orientation: bool = True,
    convert_to_srgb: bool = True,
) -> tuple[LoadedImage, bytes | None]:
    """``load_image`` on bytes already read within ``lim.max_bytes``; also returns the
    embedded ICC profile bytes (None when absent). Internal to the ``io`` package."""
    fmt = sniff_format(data[:SNIFF_BYTES])
    if fmt is None:
        raise UnsupportedFormatError("unrecognised image format")
    if fmt in UNSUPPORTED_FORMATS:
        # Refused even when a decoder plugin is registered (pillow_heif.register_heif_opener,
        # Pillow's AVIF plugin): its orientation and colour handling is not validated (D-041).
        raise UnsupportedFormatError(
            f"format {fmt} is not supported (D-041): decode it yourself and pass the pixel array"
        )
    if fmt not in lim.allowed_formats:
        raise UnsupportedFormatError(f"format {fmt} is not allowed")
    notes: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            img: Image.Image = Image.open(io.BytesIO(data), formats=[fmt])
            _check_dimensions(img.width, img.height, lim)
            # Read before decoding: some decoders (Pillow's TIFF) apply the orientation
            # themselves during load() and drop the tag.
            source_mode = img.mode
            original_size = _stored_size(img)
            orientation = _read_orientation(img, notes)
            n_frames = _count_frames(img, lim.max_frames)
            img.load()
        except (ImageTooLargeError, ImageLoadError):
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            # Pillow's own guard (MAX_IMAGE_PIXELS) can fire in open(), before ours.
            raise ImageTooLargeError(
                f"decompression-bomb guard (decoder): {exc}",
                limit_name="decoder_max_pixels",
                limit_value=Image.MAX_IMAGE_PIXELS,
                unit="px",
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
            raise ImageLoadError(f"cannot decode {fmt}: {exc}") from exc
    metadata = _metadata_presence(img, notes)
    if n_frames > 1:
        notes.append(f"{n_frames} frames: only the first (frame_index 0) is used")
    icc = img.info.get("icc_profile")
    icc_present = bool(icc)
    applied = False
    if orientation != 1:
        decoder_applied = _orientation_after_load(img) == 1
        if decoder_applied and not apply_exif_orientation:
            img = img.transpose(_UNDO[orientation])
        elif not decoder_applied and apply_exif_orientation:
            img = img.transpose(_DO[orientation])
        applied = apply_exif_orientation
    desc: str | None = None
    converted = False
    if icc_present and convert_to_srgb and isinstance(icc, bytes):
        if img.mode in ("RGB", "CMYK", "L"):
            img, desc, converted = _convert_icc(img, icc, notes)
        else:
            notes.append(f"ICC profile not applied to mode {img.mode}: pixels assumed sRGB")
    elif icc_present:
        notes.append("embedded ICC profile ignored (convert_to_srgb=False)")
    rgb = _to_rgb_8bit(img, notes)
    arr = np.asarray(rgb, dtype=np.uint8)
    bgr: BGRImage = np.ascontiguousarray(arr[:, :, ::-1])
    _check_dimensions(bgr.shape[1], bgr.shape[0], lim)
    return LoadedImage(
        bgr=bgr,
        source_format=fmt,
        source_mode=source_mode,
        original_size=original_size,
        exif_orientation=orientation,
        orientation_applied=applied,
        icc_profile_present=icc_present,
        icc_profile_description=desc,
        converted_to_srgb=converted,
        n_frames=n_frames,
        warnings=tuple(notes),
        metadata_present=metadata,
        gps_present="gps" in metadata,
    ), (icc if icc_present and isinstance(icc, bytes) else None)
