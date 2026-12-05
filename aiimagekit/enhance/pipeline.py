"""``enhance``: white balance -> denoise -> exposure, each step optional, every step recorded.

The order is fixed:

1. **White balance** first: it is a linear-light correction that assumes the encoded values
   still relate to the light as the camera recorded it; a gamma curve, a stretch or a
   denoiser applied before it would break that relation.
2. **Denoise** second: on the original tone curve the noise has its captured level, so the
   automatic strength (measured noise sigma) is right; brightening first would amplify the
   noise in the shadows unevenly.
3. **Exposure** last: tone is a display decision and comes after the signal is cleaned.

Each step argument takes ``None`` / ``False`` (skip), ``True`` (the step's defaults), a
method name, or a mapping of keyword arguments for the step's own function
(``aiimagekit.color.white_balance``, ``denoise``, ``correct_exposure``).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from ..color.illuminant import IlluminantMethod
from ..color.white_balance import Adaptation
from ..color.white_balance import white_balance as _white_balance
from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage
from ._common import EnhanceResult, EnhanceStep, check_image, choice, measure
from .denoise import denoise as _denoise
from .exposure import correct_exposure as _correct_exposure

#: The fixed order of the pipeline steps.
ORDER = ("white_balance", "denoise", "exposure")

StepSpec = bool | str | Mapping[str, Any] | None


def _kwargs(name: str, spec: StepSpec, func: Callable[..., Any]) -> dict[str, Any] | None:
    """Keyword arguments for a step, or None to skip it."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return {}
    if isinstance(spec, str):
        return {"method": spec}
    if isinstance(spec, Mapping):
        allowed = set(inspect.signature(func).parameters) - {"image"}
        unknown = sorted(str(k) for k in spec if k not in allowed)
        if unknown:
            raise InvalidParameterError(
                f"{name}: unknown option(s) {unknown}; allowed: {sorted(allowed)}"
            )
        return dict(spec)
    raise InvalidParameterError(
        f"{name} must be None, a bool, a method name or a mapping of options, "
        f"got {type(spec).__name__}"
    )


def _white_balance_step(img: BGRImage, kw: dict[str, Any]) -> tuple[BGRImage, EnhanceStep]:
    for key, enum in (("method", IlluminantMethod), ("adaptation", Adaptation)):
        if key in kw:
            choice(f"white_balance {key}", str(kw[key]), tuple(x.value for x in enum))
    r = _white_balance(img, **kw)
    params: dict[str, Any] = {
        "adaptation": r.adaptation.value,
        "illuminant_rgb": None if r.illuminant is None else np.round(r.illuminant, 6).tolist(),
        "cast_before_chroma": None if r.cast_before is None else round(r.cast_before.chroma, 4),
        "cast_after_chroma": None if r.cast_after is None else round(r.cast_after.chroma, 4),
        "verdict": r.verdict.value,
        "accuracy": r.accuracy,
    }
    if r.image is not None:
        out: BGRImage = np.ascontiguousarray(r.image, dtype=np.uint8)
        note = "; ".join(r.warnings)
    else:
        out = img.copy()
        note = "not applied: " + ("; ".join(r.warnings) or "estimate refused")
    before = measure(img)
    after = before if r.image is None else measure(out)
    return out, EnhanceStep("white_balance", r.source, params, before, after, r.applied, note)


def enhance(
    image: npt.NDArray[Any],
    *,
    white_balance: StepSpec = None,
    denoise: StepSpec = True,
    exposure: StepSpec = True,
) -> EnhanceResult:
    """Enhance a uint8 BGR (or gray) image for display or downstream use.

    Runs, in this fixed order and each only when asked: white balance (default off), denoise
    (default on, ``nl_means`` with automatic strength), exposure (default on, ``gamma_auto``).
    A white-balance estimate the library judges unreliable is not applied (the step is
    recorded with ``applied=False``) unless ``{"force": True}`` is passed.

    Returns a new image and one ``EnhanceStep`` per step that ran, in order. The input is
    never modified; the output is byte-identical for the same input and options.

    Do not measure on the result: colour measurements and quality verdicts (``analyze``,
    ``assess_quality``, ``measure_region``) belong on the original image. Enhancement changes
    the measured values, and denoising can hide blur.
    """
    src = check_image(image)
    plan = (
        ("white_balance", _kwargs("white_balance", white_balance, _white_balance)),
        ("denoise", _kwargs("denoise", denoise, _denoise)),
        ("exposure", _kwargs("exposure", exposure, _correct_exposure)),
    )
    img = src
    steps: list[EnhanceStep] = []
    for name, kw in plan:
        if kw is None:
            continue
        if name == "white_balance":
            img, step = _white_balance_step(img, kw)
        else:
            func = _denoise if name == "denoise" else _correct_exposure
            r = func(img, **kw)
            img, step = r.image, r.steps[0]
        steps.append(step)
    if not steps:
        img = src.copy()
    before = steps[0].before if steps else measure(src)
    after = steps[-1].after if steps else before
    return EnhanceResult(img, tuple(steps), before, after)
