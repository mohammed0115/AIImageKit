"""Measure the colour of a region, and check a white (neutral) reference in the scene.

Region means are taken in *linear* RGB (physically: averaging light) and then converted to
Lab. A white reference (a sheet of paper, a white patch) cannot give the true colour of a
surface, but it measures what spoils colour: white-balance cast (its chroma C*), exposure
(its L*) and uneven lighting (the largest Delta-E between its four quadrants).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import BoolArray, FloatArray, Measurement, Verdict, as_bgr, worst
from .chart import ColorCorrection
from .convert import lab_to_hex, linear_rgb_to_lab, srgb_decode_u8
from .delta_e import delta_e_2000

Region = BoolArray | tuple[int, int, int, int]  # mask, or (x, y, width, height) in px


def _mask(shape: tuple[int, int], region: Region) -> BoolArray:
    if isinstance(region, tuple):
        x, y, w, h = region
        if w <= 0 or h <= 0:
            raise InvalidParameterError("region width and height must be positive")
        m = np.zeros(shape, dtype=bool)
        m[max(0, y) : y + h, max(0, x) : x + w] = True
        return m
    given = np.asarray(region, dtype=bool)
    if given.shape != shape:
        raise InvalidParameterError(f"mask shape {given.shape} != image shape {shape}")
    return given


def _linear_pixels(bgr_px: npt.NDArray[np.uint8], correction: ColorCorrection | None) -> FloatArray:
    lin = srgb_decode_u8(bgr_px[:, ::-1])
    if correction is not None:
        lin = np.clip(correction.apply_linear(lin), 0.0, 1.0)
    return lin


@dataclass(frozen=True)
class RegionColor:
    n_pixels: int
    mean_lab: FloatArray
    hex: str
    lightness_p05: float
    lightness_p95: float
    lab_std: FloatArray
    clipped_fraction: float
    corrected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pixels": self.n_pixels,
            "mean_lab": np.round(self.mean_lab, 4).tolist(),
            "hex": self.hex,
            "lightness_p05_p95": [round(self.lightness_p05, 3), round(self.lightness_p95, 3)],
            "lab_std": np.round(self.lab_std, 4).tolist(),
            "clipped_fraction": round(self.clipped_fraction, 6),
            "chart_corrected": self.corrected,
        }


def measure_region(
    image: npt.NDArray[np.uint8],
    region: Region,
    correction: ColorCorrection | None = None,
    min_pixels: int = 25,
) -> RegionColor:
    """Colour statistics of ``region`` (optionally after a chart correction)."""
    bgr = as_bgr(image)
    m = _mask((bgr.shape[0], bgr.shape[1]), region)
    px = bgr[m]
    if len(px) < min_pixels:
        raise InvalidParameterError(f"region has {len(px)} pixels, need {min_pixels}")
    clipped = float(((px >= 255) | (px <= 0)).any(axis=1).mean())
    lin = _linear_pixels(px, correction)
    lab_px = linear_rgb_to_lab(lin)
    mean_lab = linear_rgb_to_lab(lin.mean(axis=0))
    p05, p95 = (float(v) for v in np.percentile(lab_px[:, 0], [5, 95]))
    return RegionColor(
        n_pixels=len(px),
        mean_lab=mean_lab,
        hex=lab_to_hex(mean_lab),
        lightness_p05=p05,
        lightness_p95=p95,
        lab_std=lab_px.std(axis=0),
        clipped_fraction=clipped,
        corrected=correction is not None,
    )


@dataclass(frozen=True)
class WhiteReferenceThresholds:
    max_chroma: float = 4.0  # C* of the white: colour cast
    min_lightness: float = 78.0
    max_lightness: float = 96.0
    max_uniformity_delta_e: float = 3.0  # largest dE2000 between quadrants


@dataclass(frozen=True)
class WhiteReferenceReport:
    lab: FloatArray
    chroma: Measurement
    lightness_min: Measurement
    lightness_max: Measurement
    uniformity: Measurement

    @property
    def verdict(self) -> Verdict:
        return worst(
            self.chroma.verdict,
            self.lightness_min.verdict,
            self.lightness_max.verdict,
            self.uniformity.verdict,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "lab": np.round(self.lab, 4).tolist(),
            "measurements": [
                m.to_dict()
                for m in (self.chroma, self.lightness_min, self.lightness_max, self.uniformity)
            ],
        }


def check_white_reference(
    image: npt.NDArray[np.uint8],
    region: Region,
    thresholds: WhiteReferenceThresholds | None = None,
) -> WhiteReferenceReport:
    t = thresholds or WhiteReferenceThresholds()
    bgr = as_bgr(image)
    m = _mask((bgr.shape[0], bgr.shape[1]), region)
    ys, xs = np.nonzero(m)
    if len(ys) < 100:
        raise InvalidParameterError("white reference region needs at least 100 pixels")
    lin = _linear_pixels(bgr[ys, xs], None)
    lab = linear_rgb_to_lab(lin.mean(axis=0))
    my, mx = np.median(ys), np.median(xs)
    quads = []
    for sy in (ys < my, ys >= my):
        for sx in (xs < mx, xs >= mx):
            sel = sy & sx
            if sel.sum() >= 20:
                quads.append(linear_rgb_to_lab(lin[sel].mean(axis=0)))
    uni: float | None = None
    if len(quads) == 4:
        uni = max(float(delta_e_2000(a, b)) for i, a in enumerate(quads) for b in quads[i + 1 :])
    chroma = float(np.hypot(lab[1], lab[2]))
    return WhiteReferenceReport(
        lab=lab,
        chroma=Measurement("white.chroma", chroma, t.max_chroma, unit="C*"),
        lightness_min=Measurement(
            "white.lightness_min", float(lab[0]), t.min_lightness, False, "L*"
        ),
        lightness_max=Measurement(
            "white.lightness_max", float(lab[0]), t.max_lightness, True, "L*"
        ),
        uniformity=Measurement(
            "white.uniformity_delta_e", uni, t.max_uniformity_delta_e, unit="dE2000"
        ),
    )


def compare_colors(lab_a: npt.ArrayLike, lab_b: npt.ArrayLike) -> float:
    """CIEDE2000 between two Lab colours."""
    return float(delta_e_2000(lab_a, lab_b))
