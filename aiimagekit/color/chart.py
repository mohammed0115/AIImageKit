"""Colour-chart calibration: sample known patches, fit a correction, report Delta-E.

The chart is described in its own plane (any unit, e.g. millimetres): each patch has a centre,
a side length and a reference CIELAB value (D65). A homography maps chart-plane points to
image pixels (see ``aiimagekit.geometry``). The correction is fitted by linear least squares
in *linear* sRGB, where illumination and white-balance errors are (close to) linear:

* ``diagonal`` - per-channel gains (von Kries-style white balance), 3 parameters;
* ``matrix``   - full 3x3 matrix (white balance + channel cross-talk), 9 parameters;
* ``affine``   - 3x3 matrix + offset (also veiling flare / black level), 12 parameters.

Delta-E is CIEDE2000 between corrected patches and the reference. When there are enough
patches, a leave-one-out score (fit without patch i, judge patch i) estimates the error on
colours the fit has not seen; the in-sample score alone is optimistic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import DetectionError, InvalidParameterError
from ..core.types import BGRImage, FloatArray, Measurement, Verdict, as_bgr, worst
from ..geometry.homography import apply_homography
from .convert import (
    bgr_u8_to_lab,
    lab_to_linear_rgb,
    linear_rgb_to_lab,
    srgb_decode,
    srgb_decode_u8,
    srgb_encode,
)
from .delta_e import delta_e_2000


@dataclass(frozen=True)
class ChartPatch:
    name: str
    lab: tuple[float, float, float]
    center: tuple[float, float]  # chart-plane units
    size: float  # side of the square patch, chart-plane units


@dataclass(frozen=True)
class ColorChart:
    """A planar chart of square patches with reference Lab values."""

    name: str
    patches: tuple[ChartPatch, ...]

    def __post_init__(self) -> None:
        if len(self.patches) < 3:
            raise InvalidParameterError("a chart needs at least 3 patches")

    @property
    def reference_lab(self) -> FloatArray:
        return np.array([p.lab for p in self.patches], dtype=np.float64)

    @classmethod
    def grid(
        cls,
        name: str,
        labs: Sequence[tuple[float, float, float]],
        cols: int,
        patch_size: float,
        gap: float,
        origin: tuple[float, float] = (0.0, 0.0),
        names: Sequence[str] | None = None,
    ) -> ColorChart:
        """Patches row by row, ``cols`` per row, top-left patch corner at ``origin``."""
        if cols < 1 or patch_size <= 0 or gap < 0:
            raise InvalidParameterError("need cols >= 1, patch_size > 0, gap >= 0")
        step = patch_size + gap
        patches = []
        for i, lab in enumerate(labs):
            r, c = divmod(i, cols)
            cx = origin[0] + c * step + patch_size / 2
            cy = origin[1] + r * step + patch_size / 2
            label = names[i] if names is not None else f"P{i + 1:02d}"
            lab3 = (float(lab[0]), float(lab[1]), float(lab[2]))
            patches.append(ChartPatch(label, lab3, (cx, cy), patch_size))
        return cls(name, tuple(patches))


@dataclass(frozen=True)
class ChartSample:
    """Robust (median) BGR of every patch as observed; NaN rows are patches not sampled."""

    observed_bgr: FloatArray  # (N, 3), 0-255
    n_pixels: npt.NDArray[np.int64]
    clipped: npt.NDArray[np.bool_]  # a channel at 0/255 inside the patch: unusable

    @property
    def usable(self) -> npt.NDArray[np.bool_]:
        out: npt.NDArray[np.bool_] = np.isfinite(self.observed_bgr).all(axis=1) & ~self.clipped
        return out


def sample_chart(
    image: npt.NDArray[np.uint8],
    chart: ColorChart,
    chart_to_image: npt.ArrayLike,
    inset: float = 0.2,
    min_pixels: int = 25,
) -> ChartSample:
    """Median colour inside each patch, shrunk by ``inset`` of its side on every edge."""
    if not 0.0 <= inset < 0.5:
        raise InvalidParameterError("inset must be in [0, 0.5)")
    bgr = as_bgr(image)
    h_mat = np.asarray(chart_to_image, dtype=np.float64)
    hh, ww = bgr.shape[:2]
    obs = np.full((len(chart.patches), 3), np.nan)
    counts = np.zeros(len(chart.patches), dtype=np.int64)
    clipped = np.zeros(len(chart.patches), dtype=bool)
    for i, p in enumerate(chart.patches):
        half = p.size * (0.5 - inset)
        cx, cy = p.center
        corners = np.array(
            [
                [cx - half, cy - half],
                [cx + half, cy - half],
                [cx + half, cy + half],
                [cx - half, cy + half],
            ]
        )
        poly = apply_homography(h_mat, corners)
        if not np.isfinite(poly).all():
            continue
        xmin, ymin = float(np.min(poly[:, 0])), float(np.min(poly[:, 1]))
        xmax, ymax = float(np.max(poly[:, 0])), float(np.max(poly[:, 1]))
        if xmin < 0 or ymin < 0 or xmax > ww - 1 or ymax > hh - 1:
            continue
        bx0, by0 = int(np.floor(xmin)), int(np.floor(ymin))
        bx1, by1 = int(np.ceil(xmax)) + 1, int(np.ceil(ymax)) + 1
        mask = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        local = np.round((poly - [bx0, by0]) * 16).astype(np.int32)
        cv2.fillConvexPoly(mask, local, (1,), cv2.LINE_8, 4)
        px = bgr[by0:by1, bx0:bx1][mask.astype(bool)]
        counts[i] = len(px)
        if len(px) < min_pixels:
            continue
        obs[i] = np.median(px, axis=0)
        # Clipped: more than 5 % of the patch has a channel at 0 or 255 (information lost).
        clipped[i] = bool(((px >= 255) | (px <= 0)).any(axis=1).mean() > 0.05)
    return ChartSample(obs, counts, clipped)


class CorrectionModel(StrEnum):
    DIAGONAL = "diagonal"
    MATRIX = "matrix"
    AFFINE = "affine"


_N_PARAMS = {CorrectionModel.DIAGONAL: 1, CorrectionModel.MATRIX: 3, CorrectionModel.AFFINE: 4}


@dataclass(frozen=True)
class ColorCorrection:
    """A fitted linear-RGB correction. ``coefficients`` maps [r, g, b(, 1)] rows to RGB."""

    model: CorrectionModel
    coefficients: FloatArray  # (3, 3) diagonal/matrix, (4, 3) affine

    def apply_linear(self, rgb_lin: npt.ArrayLike) -> FloatArray:
        x = np.asarray(rgb_lin, dtype=np.float64)
        if self.model is CorrectionModel.AFFINE:
            x = np.concatenate([x, np.ones((*x.shape[:-1], 1))], axis=-1)
        out: FloatArray = x @ self.coefficients
        return out

    def apply_bgr_u8(self, image: npt.ArrayLike) -> BGRImage:
        """Correct an 8-bit BGR image or array of BGR colours (output gamut-clipped)."""
        arr = np.asarray(image)
        if arr.dtype == np.uint8:
            lin = srgb_decode_u8(arr[..., ::-1])
        else:
            lin = srgb_decode(arr.astype(np.float64)[..., ::-1] / 255.0)
        rgb = srgb_encode(self.apply_linear(lin))
        out: BGRImage = np.round(rgb[..., ::-1] * 255.0).astype(np.uint8)
        return out

    def apply_bgr_float(self, bgr: npt.ArrayLike) -> FloatArray:
        """Like ``apply_bgr_u8`` without rounding: for measuring means."""
        arr = np.asarray(bgr, dtype=np.float64)
        rgb = srgb_encode(self.apply_linear(srgb_decode(arr[..., ::-1] / 255.0)))
        out: FloatArray = rgb[..., ::-1] * 255.0
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model.value, "coefficients": np.round(self.coefficients, 8).tolist()}


def fit_correction(
    observed_bgr: npt.ArrayLike, reference_lab: npt.ArrayLike, model: CorrectionModel | str
) -> ColorCorrection:
    """Least-squares correction from observed patch BGR (0-255) to reference Lab."""
    m = CorrectionModel(model)
    obs = srgb_decode(np.asarray(observed_bgr, dtype=np.float64)[:, ::-1] / 255.0)
    target = lab_to_linear_rgb(reference_lab)
    n_needed = _N_PARAMS[m]
    if len(obs) < max(n_needed, 1) or len(obs) != len(target):
        raise InvalidParameterError(f"model {m.value} needs at least {n_needed} patches")
    if m is CorrectionModel.DIAGONAL:
        denom = (obs**2).sum(axis=0)
        if np.any(denom <= 0):
            raise InvalidParameterError("observed patches are black in some channel")
        coeffs = np.diag((obs * target).sum(axis=0) / denom)
    else:
        design = obs if m is CorrectionModel.MATRIX else np.hstack([obs, np.ones((len(obs), 1))])
        coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
    return ColorCorrection(m, np.asarray(coeffs, dtype=np.float64))


@dataclass(frozen=True)
class CalibrationThresholds:
    """Requirement source: delta-E2000 mean <= 3 and max <= 6 against a chart."""

    max_mean_delta_e: float = 3.0
    max_max_delta_e: float = 6.0
    min_patches: int = 6

    def __post_init__(self) -> None:
        if self.max_mean_delta_e <= 0 or self.max_max_delta_e <= 0 or self.min_patches < 3:
            raise InvalidParameterError("invalid calibration thresholds")


@dataclass(frozen=True)
class CalibrationReport:
    chart_name: str
    correction: ColorCorrection | None
    patch_names: tuple[str, ...]
    used: npt.NDArray[np.bool_]
    delta_e_before: FloatArray  # per patch, NaN where unusable
    delta_e_after: FloatArray
    delta_e_loo: FloatArray | None  # leave-one-out, per patch
    mean_after: Measurement
    max_after: Measurement
    notes: tuple[str, ...] = field(default=())

    @property
    def verdict(self) -> Verdict:
        if self.correction is None:
            return Verdict.NOT_MEASURED
        return worst(self.mean_after.verdict, self.max_after.verdict)

    def to_dict(self) -> dict[str, Any]:
        def _r(a: FloatArray | None) -> list[float | None] | None:
            if a is None:
                return None
            return [None if not np.isfinite(v) else round(float(v), 4) for v in a]

        def _stat(a: FloatArray | None, fn: str) -> float | None:
            if a is None:
                return None
            v = a[np.isfinite(a)]
            if not len(v):
                return None
            if fn == "mean":
                return round(float(np.mean(v)), 4)
            if fn == "max":
                return round(float(np.max(v)), 4)
            return round(float(np.percentile(v, 95)), 4)

        return {
            "verdict": self.verdict.value,
            "chart": self.chart_name,
            "n_patches": len(self.patch_names),
            "n_used": int(self.used.sum()),
            "correction": None if self.correction is None else self.correction.to_dict(),
            "delta_e2000": {
                "before": {
                    "mean": _stat(self.delta_e_before, "mean"),
                    "p95": _stat(self.delta_e_before, "p95"),
                    "max": _stat(self.delta_e_before, "max"),
                },
                "after": {
                    "mean": _stat(self.delta_e_after, "mean"),
                    "p95": _stat(self.delta_e_after, "p95"),
                    "max": _stat(self.delta_e_after, "max"),
                },
                "leave_one_out": None
                if self.delta_e_loo is None
                else {
                    "mean": _stat(self.delta_e_loo, "mean"),
                    "max": _stat(self.delta_e_loo, "max"),
                },
            },
            "per_patch": [
                {"name": n, "used": bool(u), "before": b, "after": a}
                for n, u, b, a in zip(
                    self.patch_names,
                    self.used.tolist(),
                    _r(self.delta_e_before) or [],
                    _r(self.delta_e_after) or [],
                    strict=True,
                )
            ],
            "measurements": [self.mean_after.to_dict(), self.max_after.to_dict()],
            "notes": list(self.notes),
        }


def calibrate(
    sample: ChartSample,
    chart: ColorChart,
    model: CorrectionModel | str = CorrectionModel.MATRIX,
    thresholds: CalibrationThresholds | None = None,
) -> CalibrationReport:
    """Fit ``model`` on the usable patches and report Delta-E before/after (+ leave-one-out)."""
    t = thresholds or CalibrationThresholds()
    m = CorrectionModel(model)
    ref = chart.reference_lab
    used = sample.usable
    names = tuple(p.name for p in chart.patches)
    notes: list[str] = []
    n_clipped = int((sample.clipped & np.isfinite(sample.observed_bgr).all(axis=1)).sum())
    if n_clipped:
        notes.append(f"{n_clipped} patch(es) clipped (0 or 255): excluded from the fit")
    n_missing = int((~np.isfinite(sample.observed_bgr).all(axis=1)).sum())
    if n_missing:
        notes.append(f"{n_missing} patch(es) not sampled (outside the image or too small)")
    before = np.full(len(ref), np.nan)
    after = np.full(len(ref), np.nan)
    if used.any():
        before[used] = delta_e_2000(bgr_u8_to_lab(sample.observed_bgr[used]), ref[used])
    min_n = max(t.min_patches, _N_PARAMS[m] + 1)
    if int(used.sum()) < min_n:
        notes.append(f"only {int(used.sum())} usable patches; {m.value} needs {min_n}")
        return CalibrationReport(
            chart.name,
            None,
            names,
            used,
            before,
            after,
            None,
            Measurement("color.delta_e2000_mean", None, t.max_mean_delta_e),
            Measurement("color.delta_e2000_max", None, t.max_max_delta_e),
            tuple(notes),
        )
    corr = fit_correction(sample.observed_bgr[used], ref[used], m)
    lab_after = linear_rgb_to_lab(
        np.clip(corr.apply_linear(srgb_decode(sample.observed_bgr[used][:, ::-1] / 255.0)), 0, 1)
    )
    after[used] = delta_e_2000(lab_after, ref[used])
    loo: FloatArray | None = None
    idx = np.flatnonzero(used)
    if len(idx) >= min_n + 1:
        loo = np.full(len(ref), np.nan)
        for k in idx:
            keep = idx[idx != k]
            c_k = fit_correction(sample.observed_bgr[keep], ref[keep], m)
            lin = srgb_decode(sample.observed_bgr[k][::-1] / 255.0)
            loo[k] = float(
                delta_e_2000(linear_rgb_to_lab(np.clip(c_k.apply_linear(lin), 0, 1)), ref[k])
            )
    else:
        notes.append("too few patches for a leave-one-out estimate")
    finite = after[np.isfinite(after)]
    return CalibrationReport(
        chart.name,
        corr,
        names,
        used,
        before,
        after,
        loo,
        Measurement(
            "color.delta_e2000_mean", float(finite.mean()), t.max_mean_delta_e, unit="dE2000"
        ),
        Measurement("color.delta_e2000_max", float(finite.max()), t.max_max_delta_e, unit="dE2000"),
        tuple(notes),
    )


def calibrate_from_image(
    image: npt.NDArray[np.uint8],
    chart: ColorChart,
    chart_to_image: npt.ArrayLike,
    model: CorrectionModel | str = CorrectionModel.MATRIX,
    thresholds: CalibrationThresholds | None = None,
    inset: float = 0.2,
) -> CalibrationReport:
    sample = sample_chart(image, chart, chart_to_image, inset)
    if not sample.usable.any():
        raise DetectionError("no chart patch could be sampled in the image")
    return calibrate(sample, chart, model, thresholds)
