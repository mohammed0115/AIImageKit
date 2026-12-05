"""Result types and helpers shared by the enhancement operations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidImageError, InvalidParameterError
from ..core.types import BGRImage, as_bgr, to_gray
from ..quality.exposure import assess_exposure
from ..quality.noise import immerkaer_sigma

#: Attached to every enhancement result. Enhancement is for display and downstream use only.
MEASURE_ON_ORIGINAL_NOTE = (
    "enhanced image for display or downstream use; measure colour and judge quality "
    "(blur, exposure, noise, glare) on the original image"
)


@dataclass(frozen=True)
class ImageStats:
    """Measurements taken with the library's own quality code (``aiimagekit.quality``).

    ``noise_sigma``: Immerkaer estimate with the strongest 10 % of edges left out (the
    ``assess_noise`` default). ``mean_luma``, ``luma_p01``, ``luma_p99``: Rec.601 luma.
    ``shadow_fraction`` / ``highlight_fraction``: crushed / clipped pixels as in
    ``assess_exposure`` with its default thresholds.
    """

    noise_sigma: float
    mean_luma: float
    luma_p01: float
    luma_p99: float
    shadow_fraction: float
    highlight_fraction: float

    def to_dict(self) -> dict[str, float]:
        return {
            "noise_sigma": round(self.noise_sigma, 6),
            "mean_luma": round(self.mean_luma, 6),
            "luma_p01": round(self.luma_p01, 6),
            "luma_p99": round(self.luma_p99, 6),
            "shadow_fraction": round(self.shadow_fraction, 6),
            "highlight_fraction": round(self.highlight_fraction, 6),
        }


def measure(bgr: BGRImage) -> ImageStats:
    """Noise and exposure statistics of a uint8 BGR image."""
    exp = assess_exposure(bgr)
    sigma = immerkaer_sigma(to_gray(bgr), exclude_edges=True)
    return ImageStats(
        noise_sigma=sigma,
        mean_luma=exp.mean_luma,
        luma_p01=exp.luma_p01,
        luma_p99=exp.luma_p99,
        shadow_fraction=float(exp.shadows.value or 0.0),
        highlight_fraction=float(exp.highlights.value or 0.0),
    )


@dataclass(frozen=True)
class EnhanceStep:
    """One operation of an enhancement: what ran, with which parameters, and its effect.

    ``applied`` is False when the step ran but left the image unchanged on purpose (e.g. the
    exposure was already within tolerance, or a white-balance estimate was refused);
    ``note`` says why.
    """

    operation: str  # "white_balance", "denoise" or "exposure"
    method: str
    params: dict[str, Any]
    before: ImageStats
    after: ImageStats
    applied: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "method": self.method,
            "params": dict(self.params),
            "applied": self.applied,
            "note": self.note,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
        }


@dataclass(frozen=True)
class EnhanceResult:
    """An enhanced image and the record of how it was made.

    ``image`` is a new uint8 BGR array (H x W x 3); the input is never modified. ``before``
    and ``after`` measure the input and the output of the whole operation, ``steps`` each
    operation in the order it ran. The enhanced image is for display or downstream use:
    measure colour and judge quality on the original (``note``).
    """

    image: BGRImage
    steps: tuple[EnhanceStep, ...]
    before: ImageStats
    after: ImageStats
    note: str = field(default=MEASURE_ON_ORIGINAL_NOTE)

    @property
    def params(self) -> dict[str, dict[str, Any]]:
        """``{operation: {"method": ..., **parameters}}`` for every step."""
        return {s.operation: {"method": s.method, **s.params} for s in self.steps}

    @property
    def applied(self) -> bool:
        """True when at least one step changed the image."""
        return any(s.applied for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready record (the pixels are not included)."""
        return {
            "shape": list(self.image.shape),
            "applied": self.applied,
            "steps": [s.to_dict() for s in self.steps],
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "note": self.note,
        }


def check_image(image: npt.NDArray[Any]) -> BGRImage:
    """Validate the input like the rest of the library (``as_bgr``): uint8, BGR or gray
    (gray is expanded to 3 channels), at least 8 x 8. 4-channel input is refused: drop or
    composite the alpha channel first (``load_image`` drops it)."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        raise InvalidImageError(
            "expected H x W x 3 (BGR) or H x W image, got 4 channels: drop the alpha channel "
            "first (e.g. image[:, :, :3])"
        )
    return as_bgr(arr)


def number(name: str, value: Any, *, lo: float, hi: float, lo_open: bool = False) -> float:
    """A finite real in ``[lo, hi]`` (``(lo, hi]`` with ``lo_open``); bools refused."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise InvalidParameterError(f"{name} must be a number, got {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v) or v > hi or v < lo or (lo_open and v == lo):
        side = "(" if lo_open else "["
        raise InvalidParameterError(f"{name} must be in {side}{lo}, {hi}], got {value!r}")
    return v


def integer(name: str, value: Any, *, lo: int, hi: int, odd: bool = False) -> int:
    """An int in ``[lo, hi]`` (odd when ``odd``); bools and floats refused."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise InvalidParameterError(f"{name} must be an integer, got {type(value).__name__}")
    v = int(value)
    if not lo <= v <= hi or (odd and v % 2 == 0):
        kind = "an odd integer" if odd else "an integer"
        raise InvalidParameterError(f"{name} must be {kind} in [{lo}, {hi}], got {value!r}")
    return v


def choice(name: str, value: Any, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise InvalidParameterError(f"{name} must be one of {list(allowed)}, got {value!r}")
    return value


def single(
    operation: str,
    method: str,
    params: dict[str, Any],
    src: BGRImage,
    out: BGRImage,
    *,
    applied: bool = True,
    note: str = "",
) -> EnhanceResult:
    """Wrap a one-step operation into an ``EnhanceResult``."""
    before, after = measure(src), measure(out)
    step = EnhanceStep(operation, method, params, before, after, applied, note)
    return EnhanceResult(out, (step,), before, after)
