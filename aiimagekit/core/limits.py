"""Resource limits applied before an image is decoded."""

from __future__ import annotations

from dataclasses import dataclass, field

from .exceptions import InvalidParameterError

DEFAULT_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "TIFF", "BMP"})
#: Formats ``load_image`` always refuses, whatever ``allowed_formats`` says (D-041). Their
#: decoders are Pillow plugins (pillow-heif, Pillow's AVIF plugin) that the library has not
#: validated: they handle EXIF orientation and colour (nclx) differently from the library's
#: own path, so orientation, sRGB conversion and metadata records could be wrong. Decode such
#: files yourself and pass the pixel array to ``analyze``.
UNSUPPORTED_FORMATS: frozenset[str] = frozenset({"HEIF", "AVIF"})


@dataclass(frozen=True)
class LoadLimits:
    """Limits checked *before* pixel data is decoded (header only), then once more after.

    Defaults allow a 50 MP phone photo and refuse anything larger. ``max_pixels`` is the
    decompression-bomb guard: a tiny PNG can declare 100 000 x 100 000 pixels.
    """

    max_bytes: int = 64 * 1024 * 1024
    max_width: int = 12_000
    max_height: int = 12_000
    max_pixels: int = 50_000_000
    #: Frames a multi-frame file (TIFF pages, animated WebP/PNG) may contain. Only the first
    #: frame is decoded; the count is checked with at most ``max_frames + 1`` seeks.
    max_frames: int = 64
    allowed_formats: frozenset[str] = field(default=DEFAULT_FORMATS)

    def __post_init__(self) -> None:
        for name in ("max_bytes", "max_width", "max_height", "max_pixels", "max_frames"):
            if getattr(self, name) <= 0:
                raise InvalidParameterError(f"{name} must be positive")
        if not self.allowed_formats:
            raise InvalidParameterError("allowed_formats must not be empty")
        refused = sorted(self.allowed_formats & UNSUPPORTED_FORMATS)
        if refused:
            raise InvalidParameterError(
                f"{', '.join(refused)} cannot be allowed: not supported by load_image (D-041); "
                "decode the file yourself and pass the pixel array"
            )
