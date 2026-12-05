"""Exposure from the luma histogram and channel clipping.

Under-exposure: mean luma too low *or* too many crushed shadows. Over-exposure: mean luma too
high *or* too many clipped highlights. Clipping is judged per pixel on the brightest
(highlights) / darkest-enough (shadows) channel, because one blown channel already loses colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage, Measurement, Verdict, to_gray, worst


class ExposureStatus(StrEnum):
    OK = "ok"
    UNDER = "under"
    OVER = "over"
    BOTH = "under_and_over"  # high-contrast scene: shadows crushed *and* highlights clipped


@dataclass(frozen=True)
class ExposureThresholds:
    min_mean_luma: float = 50.0
    max_mean_luma: float = 205.0
    shadow_level: int = 5  # all channels <= this → crushed shadow
    highlight_level: int = 250  # any channel >= this → clipped highlight
    max_shadow_fraction: float = 0.05
    max_highlight_fraction: float = 0.02

    def __post_init__(self) -> None:
        if not 0 <= self.min_mean_luma < self.max_mean_luma <= 255:
            raise InvalidParameterError("need 0 <= min_mean_luma < max_mean_luma <= 255")
        if not 0 <= self.shadow_level < self.highlight_level <= 255:
            raise InvalidParameterError("need 0 <= shadow_level < highlight_level <= 255")
        for f in (self.max_shadow_fraction, self.max_highlight_fraction):
            if not 0.0 <= f <= 1.0:
                raise InvalidParameterError("fractions must be in [0, 1]")


@dataclass(frozen=True)
class ExposureReport:
    mean_luma: float
    luma_p01: float
    luma_p99: float
    shadows: Measurement
    highlights: Measurement
    mean_low: Measurement
    mean_high: Measurement

    @property
    def status(self) -> ExposureStatus:
        under = Verdict.FAIL in (self.shadows.verdict, self.mean_low.verdict)
        over = Verdict.FAIL in (self.highlights.verdict, self.mean_high.verdict)
        if under and over:
            return ExposureStatus.BOTH
        if under:
            return ExposureStatus.UNDER
        if over:
            return ExposureStatus.OVER
        return ExposureStatus.OK

    @property
    def verdict(self) -> Verdict:
        return worst(
            self.shadows.verdict,
            self.highlights.verdict,
            self.mean_low.verdict,
            self.mean_high.verdict,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "status": self.status.value,
            "mean_luma": round(self.mean_luma, 4),
            "luma_p01": self.luma_p01,
            "luma_p99": self.luma_p99,
            "measurements": [
                m.to_dict() for m in (self.mean_low, self.mean_high, self.shadows, self.highlights)
            ],
        }


def assess_exposure(bgr: BGRImage, t: ExposureThresholds | None = None) -> ExposureReport:
    th = t or ExposureThresholds()
    gray = to_gray(bgr)
    mean = float(gray.mean(dtype=np.float64))
    p01, p99 = (float(v) for v in np.percentile(gray, [1, 99]))
    crushed = float((bgr.max(axis=2) <= th.shadow_level).mean())
    clipped = float((bgr.max(axis=2) >= th.highlight_level).mean())
    return ExposureReport(
        mean_luma=mean,
        luma_p01=p01,
        luma_p99=p99,
        shadows=Measurement("exposure.shadow_fraction", crushed, th.max_shadow_fraction),
        highlights=Measurement("exposure.highlight_fraction", clipped, th.max_highlight_fraction),
        mean_low=Measurement("exposure.mean_luma_min", mean, th.min_mean_luma, False, "luma"),
        mean_high=Measurement("exposure.mean_luma_max", mean, th.max_mean_luma, True, "luma"),
    )
