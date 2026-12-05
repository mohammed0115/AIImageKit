"""AIImageKit: general-purpose image intelligence.

Quick start::

    import aiimagekit as aik

    ctx = aik.analyze("photo.jpg")
    print(ctx.verdict, ctx.summary())
    payload = ctx.to_dict()  # versioned, JSON-serialisable (schema aiimagekit.visual_context)

Subpackages: ``core`` (errors, limits, types), ``io`` (safe loading), ``quality``,
``geometry``, ``color``, ``context`` (result schema).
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
from .io import LoadedImage, load_image
from .quality import QualityThresholds, assess_quality

__all__ = [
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
    "validate_context",
    "white_balance",
]
