"""AIImageKit: general-purpose image intelligence.

Quick start::

    import aiimagekit as aik

    ctx = aik.analyze("photo.jpg")
    print(ctx.verdict, ctx.summary())
    payload = ctx.to_dict()  # versioned, JSON-serialisable (schema aiimagekit.visual_context)

Errors derive from ``AIImageKitError``; ``ERROR_CODES`` maps each stable code to its class.

Subpackages: ``core`` (errors, limits, types), ``io`` (safe loading), ``quality``,
``geometry``, ``color``, ``context`` (result schema), ``enhance`` (denoise, exposure
correction; for display, never measured on: ``from aiimagekit.enhance import enhance``),
``dataset`` (index and check a folder of images; not imported here:
``from aiimagekit.dataset import index_dataset, check_dataset``), ``guidance`` (the
plain-language block of every result and its wording table) and ``capabilities`` (the
machine-readable registry for agents and tools: ``from aiimagekit import capabilities``).
"""

from ._version import __version__
from .analyze import AnalysisConfig, WhiteBalanceSettings, analyze
from .color import (
    Adaptation,
    ColorChart,
    CorrectionModel,
    IlluminantMethod,
    delta_e_2000,
    estimate_illuminant,
    white_balance,
)
from .context import SCHEMA_VERSION, VisualContext, validate_context
from .core import (
    ERROR_CODES,
    AIImageKitError,
    ImageLoadError,
    ImageTooLargeError,
    InvalidImageError,
    InvalidParameterError,
    LoadLimits,
    ResourceLimitError,
    UnsupportedFormatError,
    Verdict,
)
from .geometry import MarkerLayout
from .io import LoadedImage, load_image, save_clean, strip_metadata
from .quality import QualityThresholds, assess_quality

__all__ = [
    "ERROR_CODES",
    "SCHEMA_VERSION",
    "AIImageKitError",
    "Adaptation",
    "AnalysisConfig",
    "ColorChart",
    "CorrectionModel",
    "IlluminantMethod",
    "ImageLoadError",
    "ImageTooLargeError",
    "InvalidImageError",
    "InvalidParameterError",
    "LoadLimits",
    "LoadedImage",
    "MarkerLayout",
    "QualityThresholds",
    "ResourceLimitError",
    "UnsupportedFormatError",
    "Verdict",
    "VisualContext",
    "WhiteBalanceSettings",
    "__version__",
    "analyze",
    "assess_quality",
    "delta_e_2000",
    "estimate_illuminant",
    "load_image",
    "save_clean",
    "strip_metadata",
    "validate_context",
    "white_balance",
]
