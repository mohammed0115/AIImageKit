"""Chart-free white balance: from a neutral reference surface, or from an illuminant estimate.

Two sources for the colour of the light, in order of preference:

1. **Reference surface** - the caller marks a region known to be neutral (white or grey
   paper, a grey card, a plain wall). Its mean *linear* RGB is the light's colour as the
   camera saw it, assuming the surface is truly neutral.
2. **Illuminant estimate** - a statistical method (``aiimagekit.color.illuminant``) when no
   neutral surface is marked. Only applied when the scene fits the method's assumption.

The correction is a 3x3 linear map in linear sRGB that sends the light's colour to neutral
grey of the same luminance (Y), so overall brightness is kept:

* ``von_kries`` - diagonal gains on the sRGB channels (von Kries 1902 coefficient law);
* ``bradford``  - Bradford chromatic adaptation (Lam 1985, as used in ICC v4 and CIECAM97s)
  from the estimated white to D65, the white of sRGB. Same result on the neutral reference,
  usually better on saturated colours when the light is far from D65.

Either way the result is *relative*: it neutralises the cast relative to the chosen
reference; it does not make colours absolutely accurate. Only a chart can do that (OD-B).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import FloatArray, Measurement, Verdict, worst
from .chart import ColorCorrection, CorrectionModel
from .convert import RGB_TO_XYZ, WHITE_D65, XYZ_TO_RGB, linear_rgb_to_lab, srgb_encode
from .illuminant import (
    ACCURACY_NOTE,
    IlluminantEstimate,
    IlluminantMethod,
    IlluminantParams,
    IlluminantThresholds,
    angular_error_deg,
    check_color_image,
    decode_linear_rgb,
    estimate_illuminant,
    image_full_scale,
)
from .measure import Region, _mask

#: Bradford cone-response matrix (Lam 1985), XYZ -> sharpened LMS.
BRADFORD: FloatArray = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)
_LUMA = RGB_TO_XYZ[1]  # Y of linear sRGB
_STRIP_ROWS = 256  # apply the correction in strips to bound memory on large images


class Adaptation(StrEnum):
    VON_KRIES = "von_kries"
    BRADFORD = "bradford"


@dataclass(frozen=True)
class WhiteBalanceThresholds:
    """Limits for a usable reference and an acceptable result (provisional)."""

    min_reference_pixels: int = 100
    #: Reference pixels with a channel at full scale have lost the light's colour.
    max_reference_clipped_fraction: float = 0.01
    #: RMS rg-chromaticity spread inside the reference; above it the region is not one
    #: uniform surface (texture, mixed objects, uneven coloured light).
    max_reference_chroma_spread: float = 0.01
    #: C* of the reference after correction (measured on the encoded output).
    max_residual_chroma: float = 1.0
    #: Estimate path: angle between the re-estimated light after correction and neutral.
    max_residual_angle_deg: float = 1.0


@dataclass(frozen=True)
class Cast:
    """Colour cast as CIELAB of a neutral that should have a* = b* = 0."""

    lab: FloatArray

    @property
    def chroma(self) -> float:
        return float(np.hypot(self.lab[1], self.lab[2]))

    def to_dict(self) -> dict[str, float]:
        return {
            "L": round(float(self.lab[0]), 4),
            "a": round(float(self.lab[1]), 4),
            "b": round(float(self.lab[2]), 4),
            "C": round(self.chroma, 4),
        }


@dataclass(frozen=True)
class WhiteBalanceResult:
    """White balance outcome. ``image`` is the balanced image (input dtype and BGR order),
    ``None`` when the correction was not applied (see ``warnings``)."""

    source: str  # "reference_surface" or an IlluminantMethod value
    adaptation: Adaptation
    illuminant: FloatArray | None  # unit-length linear RGB of the light
    correction: ColorCorrection | None  # linear-RGB map (row vectors: rgb @ coefficients)
    image: npt.NDArray[Any] | None
    cast_before: Cast | None
    cast_after: Cast | None
    measurements: tuple[Measurement, ...]
    warnings: tuple[str, ...] = field(default=())
    estimate: IlluminantEstimate | None = None
    accuracy: str = ACCURACY_NOTE

    @property
    def applied(self) -> bool:
        return self.image is not None

    @property
    def verdict(self) -> Verdict:
        if self.correction is None:
            return Verdict.NOT_MEASURED
        return worst(*(m.verdict for m in self.measurements))

    @property
    def gains(self) -> FloatArray | None:
        """Per-channel gains (R, G, B) for the von Kries case; the diagonal otherwise."""
        if self.correction is None:
            return None
        out: FloatArray = np.diag(self.correction.coefficients).copy()
        return out

    def to_dict(self) -> dict[str, Any]:
        e = self.illuminant
        return {
            "source": self.source,
            "adaptation": self.adaptation.value,
            "verdict": self.verdict.value,
            "applied": self.applied,
            "illuminant_rgb": None if e is None else np.round(e, 6).tolist(),
            "correction": None if self.correction is None else self.correction.to_dict(),
            "cast_before": None if self.cast_before is None else self.cast_before.to_dict(),
            "cast_after": None if self.cast_after is None else self.cast_after.to_dict(),
            "measurements": [m.to_dict() for m in self.measurements],
            "warnings": list(self.warnings),
            "estimate": None if self.estimate is None else self.estimate.to_dict(),
            "accuracy": self.accuracy,
        }


# ----------------------------------------------------------------------------- the maps


def correction_matrix(white_rgb: npt.ArrayLike, adaptation: Adaptation | str) -> FloatArray:
    """3x3 matrix ``M`` (column convention, ``M @ rgb``) with ``M @ w = Y(w) * (1, 1, 1)``.

    ``w`` is the light's colour in linear sRGB (any positive scale).
    """
    w = np.asarray(white_rgb, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(w)) or float(np.min(w)) <= 0:
        raise InvalidParameterError(f"white must be positive in every channel, got {w}")
    y = float(_LUMA @ w)
    a = Adaptation(adaptation)
    if a is Adaptation.VON_KRIES:
        out: FloatArray = np.diag(y / w)
        return out
    lms_src = BRADFORD @ (RGB_TO_XYZ @ w)
    lms_dst = BRADFORD @ (WHITE_D65 * y)  # D65 white of sRGB, Y = WHITE_D65[1] = 1
    cat = np.linalg.inv(BRADFORD) @ np.diag(lms_dst / lms_src) @ BRADFORD
    out = XYZ_TO_RGB @ cat @ RGB_TO_XYZ
    return out


def apply_correction(image: npt.NDArray[Any], correction: ColorCorrection) -> npt.NDArray[Any]:
    """Apply a linear-RGB correction to a uint8/uint16 BGR image; output in the same dtype.

    Values pushed outside [0, 1] are clipped (gamut and full scale).
    """
    return _apply(image, correction)[0]


def _apply(image: npt.NDArray[Any], correction: ColorCorrection) -> tuple[npt.NDArray[Any], float]:
    """Corrected image and the fraction of its pixels the correction pushed out of [0, 1]
    (pixels already at 0 or full scale in the input are not counted)."""
    arr = check_color_image(image)
    full = image_full_scale(arr)
    out = np.empty_like(arr)
    n_out = 0
    for r0 in range(0, arr.shape[0], _STRIP_ROWS):
        strip = arr[r0 : r0 + _STRIP_ROWS]
        lin = correction.apply_linear(decode_linear_rgb(strip))
        was_in = ((strip > 0) & (strip < full)).all(axis=2)
        n_out += int((((lin < 0) | (lin > 1)).any(axis=2) & was_in).sum())
        enc = srgb_encode(lin)
        out[r0 : r0 + _STRIP_ROWS] = np.round(enc[..., ::-1] * full).astype(arr.dtype)
    return out, n_out / (arr.shape[0] * arr.shape[1])


def _cast_of_light(e: FloatArray) -> Cast:
    """The colour a perfect white (Y = 1) takes under light ``e``."""
    return Cast(linear_rgb_to_lab(e / float(_LUMA @ e)))


# ----------------------------------------------------------------------------- the API


def white_balance(
    image: npt.NDArray[Any],
    reference_region: Region | None = None,
    method: IlluminantMethod | str = IlluminantMethod.GREY_WORLD,
    adaptation: Adaptation | str = Adaptation.VON_KRIES,
    thresholds: WhiteBalanceThresholds | None = None,
    params: IlluminantParams | None = None,
    illuminant_thresholds: IlluminantThresholds | None = None,
    force: bool = False,
) -> WhiteBalanceResult:
    """Neutralise the colour of the light in a uint8/uint16 BGR image, without a chart.

    With ``reference_region`` (mask or ``(x, y, width, height)``), the region's mean linear
    RGB is taken as the light (``method`` is ignored). Without it, ``method`` estimates the
    light; the correction is then applied only if the estimate is reliable, unless
    ``force=True``. The result is always relative, never colorimetric (``accuracy``).
    """
    arr = check_color_image(image)
    t = thresholds or WhiteBalanceThresholds()
    a = Adaptation(adaptation)
    if reference_region is not None:
        return _from_reference(arr, reference_region, a, t)
    return _from_estimate(arr, IlluminantMethod(method), a, t, params, illuminant_thresholds, force)


def _from_reference(
    arr: npt.NDArray[Any], region: Region, a: Adaptation, t: WhiteBalanceThresholds
) -> WhiteBalanceResult:
    m = _mask((arr.shape[0], arr.shape[1]), region)
    px_code = arr[m]
    n = len(px_code)
    if n < t.min_reference_pixels:
        raise InvalidParameterError(
            f"reference region has {n} pixels, need {t.min_reference_pixels}"
        )
    full = image_full_scale(arr)
    clipped = (px_code >= full).any(axis=1)
    clipped_frac = float(clipped.mean())
    lin = decode_linear_rgb(px_code[~clipped]) if (~clipped).any() else np.zeros((0, 3))
    warnings: list[str] = []
    meas: list[Measurement] = [
        Measurement(
            "white_balance.reference_clipped_fraction",
            clipped_frac,
            t.max_reference_clipped_fraction,
        )
    ]
    if len(lin) < t.min_reference_pixels or float(np.min(lin.mean(axis=0))) <= 0:
        warnings.append("reference is clipped or black in a channel: light colour unknown")
        return WhiteBalanceResult(
            "reference_surface", a, None, None, None, None, None, tuple(meas), tuple(warnings)
        )
    s = lin.sum(axis=1)
    rg = lin[s > 1e-9, :2] / s[s > 1e-9, None]
    spread = float(np.sqrt(rg.var(axis=0).sum())) if len(rg) > 1 else None
    meas.append(
        Measurement("white_balance.reference_chroma_spread", spread, t.max_reference_chroma_spread)
    )
    white = lin.mean(axis=0)
    corr = ColorCorrection(CorrectionModel.MATRIX, correction_matrix(white, a).T)
    out, out_frac = _apply(arr, corr)
    after_px = out[m]
    after_ok = ~(after_px >= full).any(axis=1)
    cast_before = Cast(linear_rgb_to_lab(white))
    cast_after: Cast | None = None
    if after_ok.any():
        cast_after = Cast(linear_rgb_to_lab(decode_linear_rgb(after_px[after_ok]).mean(axis=0)))
    meas.append(
        Measurement(
            "white_balance.residual_chroma",
            None if cast_after is None else cast_after.chroma,
            t.max_residual_chroma,
            unit="C*",
        )
    )
    if clipped_frac > t.max_reference_clipped_fraction:
        warnings.append("part of the reference is clipped; those pixels were left out")
    if spread is not None and spread > t.max_reference_chroma_spread:
        warnings.append("reference region is not one uniform neutral surface")
    warnings += _clip_warning(out_frac)
    return WhiteBalanceResult(
        "reference_surface",
        a,
        white / np.linalg.norm(white),
        corr,
        out,
        cast_before,
        cast_after,
        tuple(meas),
        tuple(warnings),
    )


def _from_estimate(
    arr: npt.NDArray[Any],
    method: IlluminantMethod,
    a: Adaptation,
    t: WhiteBalanceThresholds,
    params: IlluminantParams | None,
    ithr: IlluminantThresholds | None,
    force: bool,
) -> WhiteBalanceResult:
    est = estimate_illuminant(arr, method, None, params, ithr)
    warnings = list(est.warnings)
    if est.illuminant is None:
        return WhiteBalanceResult(
            method.value, a, None, None, None, None, None, (), tuple(warnings), est
        )
    e = est.illuminant
    corr = ColorCorrection(CorrectionModel.MATRIX, correction_matrix(e, a).T)
    cast_before = _cast_of_light(e)
    if not est.reliable and not force:
        warnings.append("not applied: the scene does not fit the method's assumption")
        return WhiteBalanceResult(
            method.value,
            a,
            e,
            corr,
            None,
            cast_before,
            None,
            est.measurements,
            tuple(warnings),
            est,
        )
    out, out_frac = _apply(arr, corr)
    again = estimate_illuminant(out, method, None, params, ithr)
    residual: float | None = None
    cast_after: Cast | None = None
    if again.illuminant is not None:
        residual = float(angular_error_deg(again.illuminant, np.ones(3)))
        cast_after = _cast_of_light(again.illuminant)
    meas = (
        *est.measurements,
        Measurement(
            "white_balance.residual_angle_deg", residual, t.max_residual_angle_deg, unit="deg"
        ),
    )
    if force and not est.reliable:
        warnings.append("applied with force=True although the scene does not fit the method")
    warnings += _clip_warning(out_frac)
    return WhiteBalanceResult(
        method.value, a, e, corr, out, cast_before, cast_after, meas, tuple(warnings), est
    )


def _clip_warning(frac: float) -> list[str]:
    if frac > 0.001:
        return [f"correction pushed {100 * frac:.2f}% of pixels out of gamut or full scale"]
    return []
