"""Specular highlights (glare): bright, nearly colourless, connected regions.

A pixel is specular when its brightest channel is at least ``min_value`` and its saturation
``(max - min) / max`` is at most ``max_saturation`` (a mirror reflection of a white light
carries the light's colour, not the surface's: the dichromatic reflection model, Shafer 1985).
Connected regions smaller than ``min_blob_px`` are ignored as noise. The verdict compares the
specular area fraction to ``max_fraction``.

Specular versus diffuse (D-039): a mirror reflection of the light source is normally far
brighter than a lit matte surface, so the camera clips it. A region counts as glare only when
it contains a *core* pixel whose brightest channel is at least ``min_core_value`` (default 250,
hysteresis as in Canny's edge linking): the whole connected bright region is then counted.
A white or light-grey matte surface that is correctly exposed (no clipped core) is diffuse,
not glare. ``min_core_value=None`` brings back the pre-D-039 rule (every bright colourless pixel).

``region`` restricts the check to part of the image (the surface of interest, or everything
except a white subject); the fraction is then relative to the region's pixel count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..core.exceptions import InvalidParameterError
from ..core.types import BGRImage, BoolArray, Measurement, Verdict, region_mask


@dataclass(frozen=True)
class GlareThresholds:
    min_value: int = 240
    max_saturation: float = 0.12
    min_blob_px: int = 4
    max_fraction: float = 0.01
    max_regions_reported: int = 10
    #: A bright region counts as glare only if one of its pixels reaches this value in its
    #: brightest channel (a clipped specular core). The effective core level is
    #: ``max(min_core_value, min_value)``. ``None``: no core needed (pre-D-039 behaviour).
    min_core_value: int | None = 250

    def __post_init__(self) -> None:
        if not 0 < self.min_value <= 255:
            raise InvalidParameterError("min_value must be in (0, 255]")
        if self.min_core_value is not None and not 0 < self.min_core_value <= 255:
            raise InvalidParameterError("min_core_value must be in (0, 255] or None")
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
    #: Pixels the check looked at (the whole image, or the region), at the analysis scale.
    checked_px: int = 0
    #: True when the check was restricted to a region.
    region: bool = False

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
            "checked_px": self.checked_px,
            "region": self.region,
        }


def specular_mask(bgr: BGRImage, min_value: int = 240, max_saturation: float = 0.12) -> BoolArray:
    hi = bgr.max(axis=2).astype(np.int32)
    lo = bgr.min(axis=2).astype(np.int32)
    sat_ok = (hi - lo) <= max_saturation * hi
    mask: BoolArray = (hi >= min_value) & sat_ok
    return mask


def assess_glare(
    bgr: BGRImage,
    t: GlareThresholds | None = None,
    region: BoolArray | tuple[int, int, int, int] | None = None,
) -> GlareReport:
    """Glare of a uint8 BGR image, optionally only inside ``region`` (mask or x, y, w, h).

    An empty region gives a NOT_MEASURED fraction.
    """
    th = t or GlareThresholds()
    spec = specular_mask(bgr, th.min_value, th.max_saturation)
    if region is not None:
        inside = region_mask((bgr.shape[0], bgr.shape[1]), region)
        spec &= inside
        checked = int(np.count_nonzero(inside))
    else:
        checked = int(bgr.shape[0] * bgr.shape[1])
    if checked == 0:
        return GlareReport(
            fraction=Measurement("glare.fraction", None, th.max_fraction),
            n_regions=0,
            largest_region_fraction=0.0,
            regions=(),
            checked_px=0,
            region=True,
        )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(spec.astype(np.uint8), connectivity=8)
    total = float(checked)
    kept = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= th.min_blob_px]
    if th.min_core_value is not None and kept:
        core_level = max(th.min_core_value, th.min_value)
        core = spec & (bgr.max(axis=2) >= core_level)
        has_core = np.zeros(n, dtype=bool)
        has_core[np.unique(labels[core])] = True
        kept = [i for i in kept if has_core[i]]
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
        checked_px=checked,
        region=region is not None,
    )
