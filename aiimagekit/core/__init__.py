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
from .limits import DEFAULT_FORMATS, UNSUPPORTED_FORMATS, LoadLimits
from .types import (
    BGRImage,
    GrayImage,
    Measurement,
    Region,
    RGBImage,
    Verdict,
    advisory,
    as_bgr,
    region_mask,
    to_gray,
    worst,
)

__all__ = [
    "DEFAULT_FORMATS",
    "ERROR_CODES",
    "UNSUPPORTED_FORMATS",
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
    "Region",
    "ResourceLimitError",
    "UnsupportedFormatError",
    "Verdict",
    "advisory",
    "as_bgr",
    "region_mask",
    "to_gray",
    "worst",
]
