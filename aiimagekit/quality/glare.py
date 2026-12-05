"""Specular highlights (glare): bright, nearly colourless, connected regions.

A pixel is specular when its brightest channel is at least ``min_value`` and its saturation
``(max - min) / max`` is at most ``max_saturation`` (a mirror reflection of a white light
carries the light's colour, not the surface's: the dichromatic reflection model, Shafer 1985).
Connected regions smaller than ``min_blob_px`` are ignored as noise. The verdict compares the
specular area fraction to ``max_fraction``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage, BoolArray, Measurement, Verdict


@dataclass(frozen=True)
class GlareThresholds:
    min_value: int = 240
    max_saturation: float = 0.12
    min_blob_px: int = 4
    max_fraction: float = 0.01
    max_regions_reported: int = 10

    def __post_init__(self) -> None:
        if not 0 < self.min_value <= 255:
            raise InvalidParameterError("min_value must be in (0, 255]")
        if not 0.0 <= self.max_saturation <= 1.0 or not 0.0 <= self.max_fraction <= 1.0:
            raise InvalidParameterError("max_saturation and max_fraction must be in [0, 1]")
        if self.min_blob_px < 1:
            raise InvalidParameterError("min_blob_px must be >= 1")


@dataclass(frozen=True)
class GlareRegion:
    x: int
    y: int
    width: int
    height: int
    area_px: int

    def to_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "area_px": self.area_px,
        }


@dataclass(frozen=True)
class GlareReport:
    fraction: Measurement
    n_regions: int
    largest_region_fraction: float
    regions: tuple[GlareRegion, ...]  # largest first, at most max_regions_reported

    @property
    def verdict(self) -> Verdict:
        return self.fraction.verdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "fraction": self.fraction.to_dict(),
            "n_regions": self.n_regions,
            "largest_region_fraction": round(self.largest_region_fraction, 6),
            "regions": [r.to_dict() for r in self.regions],
        }


def specular_mask(bgr: BGRImage, min_value: int = 240, max_saturation: float = 0.12) -> BoolArray:
    hi = bgr.max(axis=2).astype(np.int32)
    lo = bgr.min(axis=2).astype(np.int32)
    sat_ok = (hi - lo) <= max_saturation * hi
    mask: BoolArray = (hi >= min_value) & sat_ok
    return mask


def assess_glare(bgr: BGRImage, t: GlareThresholds | None = None) -> GlareReport:
    th = t or GlareThresholds()
    raw = specular_mask(bgr, th.min_value, th.max_saturation).astype(np.uint8)
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    total = float(bgr.shape[0] * bgr.shape[1])
    kept = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= th.min_blob_px]
    kept.sort(
        key=lambda i: (
            -int(stats[i, cv2.CC_STAT_AREA]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_LEFT]),
        )
    )
    area = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in kept)
    regions = tuple(
        GlareRegion(
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
            int(stats[i, cv2.CC_STAT_AREA]),
        )
        for i in kept[: th.max_regions_reported]
    )
    largest = regions[0].area_px / total if regions else 0.0
    return GlareReport(
        fraction=Measurement("glare.fraction", area / total, th.max_fraction),
        n_regions=len(kept),
        largest_region_fraction=largest,
        regions=regions,
    )
