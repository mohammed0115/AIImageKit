"""Core building blocks: exceptions, load limits and shared types."""

from .exceptions import (
    ERROR_CODES,
    AIImageKitError,
    DetectionError,
    ImageLoadError,
    ImageTooLargeError,
    InvalidImageError,
    InvalidParameterError,
    ResourceLimitError,
    UnsupportedFormatError,
)
from .limits import DEFAULT_FORMATS, LoadLimits
from .types import (
    BGRImage,
    GrayImage,
    Measurement,
    RGBImage,
    Verdict,
    advisory,
    as_bgr,
    to_gray,
    worst,
)

__all__ = [
    "DEFAULT_FORMATS",
    "ERROR_CODES",
    "AIImageKitError",
    "BGRImage",
    "DetectionError",
    "GrayImage",
    "ImageLoadError",
    "ImageTooLargeError",
    "InvalidImageError",
    "InvalidParameterError",
    "LoadLimits",
    "Measurement",
    "RGBImage",
    "ResourceLimitError",
    "UnsupportedFormatError",
    "Verdict",
    "advisory",
    "as_bgr",
    "to_gray",
    "worst",
]
