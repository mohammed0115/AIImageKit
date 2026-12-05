"""Image enhancement for display and downstream use: denoising, exposure correction, and a
fixed-order pipeline (white balance -> denoise -> exposure).

Deterministic (same input and parameters give a byte-identical output), never modifies the
caller's array, uint8 BGR in and out. Enhancement changes the values the library measures:
measure colour and judge quality on the *original* image, not on the enhanced one.
"""

from ._common import MEASURE_ON_ORIGINAL_NOTE, EnhanceResult, EnhanceStep, ImageStats, measure
from .denoise import DenoiseMethod, denoise
from .exposure import DEFAULT_TARGET_MEAN, ExposureMethod, correct_exposure, solve_gamma
from .pipeline import ORDER, StepSpec, enhance

__all__ = [
    "DEFAULT_TARGET_MEAN",
    "MEASURE_ON_ORIGINAL_NOTE",
    "ORDER",
    "DenoiseMethod",
    "EnhanceResult",
    "EnhanceStep",
    "ExposureMethod",
    "ImageStats",
    "StepSpec",
    "correct_exposure",
    "denoise",
    "enhance",
    "measure",
    "solve_gamma",
]
