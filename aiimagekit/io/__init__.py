"""Safe image loading, and clean copies without metadata."""

from .clean import CLEAN_FORMATS, CleanImage, save_clean, strip_metadata
from .loader import IDENTIFYING_METADATA, METADATA_KINDS, LoadedImage, load_image, sniff_format

__all__ = [
    "CLEAN_FORMATS",
    "IDENTIFYING_METADATA",
    "METADATA_KINDS",
    "CleanImage",
    "LoadedImage",
    "load_image",
    "save_clean",
    "sniff_format",
    "strip_metadata",
]
