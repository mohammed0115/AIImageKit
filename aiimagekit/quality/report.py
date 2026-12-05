"""All image-quality checks in one call."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import Region, Verdict, advisory, as_bgr, to_gray, worst
from ._common import centre_crop, downscale, scaled_region
from .blur import DEFAULT_REBLUR_SIGMA, BlurReport, assess_blur
from .exposure import ExposureReport, ExposureThresholds, assess_exposure
from .glare import GlareReport, GlareThresholds, assess_glare
from .noise import NoiseReport, assess_noise


@dataclass(frozen=True)
class QualityThresholds:
    """Every limit used by ``assess_quality``. Defaults are provisional (docs/DECISION_LOG.md)."""

    analysis_side: int = 1024  # blur/exposure/glare run on the image shrunk to this long side
    noise_crop: int = 1024  # noise runs at full resolution on a centre crop this size
    #: Blur fails above this score (0 = sharp, 1 = blurred), valid range (0, 1].
    #: 1.0 turns the blur verdict off: the score never exceeds 1, so it always passes
    #: (a flat image is still not_measured).
    max_blur_score: float = 0.5
    blur_reblur_sigma: float = DEFAULT_REBLUR_SIGMA
    #: Opt-in texture guard (D-044): when neighbour steps of >= 4 grey levels cover less than
    #: this share of the judged pixels, blur is not_measured instead of scoring 1.0. 0 = off
    #: (a heavily blurred image also has few such steps, so it is then not_measured too).
    blur_min_detail_fraction: float = 0.0
    exposure: ExposureThresholds = field(default_factory=ExposureThresholds)
    glare: GlareThresholds = field(default_factory=GlareThresholds)
    #: Noise fails above this sigma (grey levels); finite and > 0. The Immerkaer estimate of
    #: 8-bit data is at most sqrt(pi/2) * 8 * 255 / 6 (about 426), so 1000 turns it off.
    max_noise_sigma: float = 6.0

    def __post_init__(self) -> None:
        if self.analysis_side < 64 or self.noise_crop < 64:
            raise InvalidParameterError("analysis_side and noise_crop must be >= 64")
        if not 0.0 < self.max_blur_score <= 1.0:  # also rejects NaN
            raise InvalidParameterError(
                f"max_blur_score must be in (0, 1] (1 turns the blur verdict off), "
                f"got {self.max_blur_score}"
            )
        if not 0.0 < self.max_noise_sigma < math.inf:  # also rejects NaN
            raise InvalidParameterError(
                f"max_noise_sigma must be finite and > 0 (1000 turns it off), "
                f"got {self.max_noise_sigma}"
            )
        if not 0.0 <= self.blur_min_detail_fraction < 1.0:
            raise InvalidParameterError(
                f"blur_min_detail_fraction must be in [0, 1), got {self.blur_min_detail_fraction}"
            )
        if not 0.5 <= self.blur_reblur_sigma <= 5.0:  # same range as assess_blur
            raise InvalidParameterError(
                f"blur_reblur_sigma must be in [0.5, 5] pixels, got {self.blur_reblur_sigma}"
            )


#: Quality checks whose failure is a WARNING finding in ``analyze``: they do not make the
#: quality or overall verdict fail (D-036). The others (blur, exposure, glare) are blocking.
ADVISORY_CHECKS: tuple[str, ...] = ("noise",)


@dataclass(frozen=True)
class QualityReport:
    blur: BlurReport
    exposure: ExposureReport
    glare: GlareReport
    noise: NoiseReport
    analysis_scale: float

    def _checks(self) -> tuple[tuple[str, Verdict], ...]:
        return (
            ("blur", self.blur.verdict),
            ("exposure", self.exposure.verdict),
            ("glare", self.glare.verdict),
            ("noise", self.noise.verdict),
        )

    @property
    def verdict(self) -> Verdict:
        """Worst of the blocking checks; an advisory check (noise) adds at most NOT_MEASURED."""
        return worst(*(advisory(v) if n in ADVISORY_CHECKS else v for n, v in self._checks()))

    def failing(self) -> list[str]:
        """Every check whose own verdict is not PASS, blocking and advisory alike."""
        return [n for n, v in self._checks() if v is not Verdict.PASS]

    def warnings(self) -> list[str]:
        """Advisory checks that failed: reported, but they do not fail the verdict."""
        return [n for n, v in self._checks() if n in ADVISORY_CHECKS and v is Verdict.FAIL]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "failing": self.failing(),
            "warnings": self.warnings(),
            "analysis_scale": round(self.analysis_scale, 6),
            "blur": self.blur.to_dict(),
            "exposure": self.exposure.to_dict(),
            "glare": self.glare.to_dict(),
            "noise": self.noise.to_dict(),
        }


def assess_quality(
    image: npt.NDArray[np.uint8],
    thresholds: QualityThresholds | None = None,
    glare_region: Region | None = None,
    blur_region: Region | None = None,
) -> QualityReport:
    """Blur, exposure, glare and noise of a uint8 BGR (or gray) image.

    ``glare_region`` (mask or ``(x, y, width, height)`` in this image's pixels) restricts the
    glare check to that part of the image; ``blur_region`` does the same for the blur
    score (D-044). Exposure and noise always see the whole image.
    """
    t = thresholds or QualityThresholds()
    bgr = as_bgr(image)
    small, scale = downscale(bgr, t.analysis_side)
    gray_small = to_gray(small)
    gray_full_crop = to_gray(np.ascontiguousarray(centre_crop(bgr, t.noise_crop)))
    return QualityReport(
        blur=assess_blur(
            gray_small,
            t.max_blur_score,
            t.blur_reblur_sigma,
            region=None
            if blur_region is None
            else scaled_region(
                (bgr.shape[0], bgr.shape[1]), blur_region, (small.shape[0], small.shape[1])
            ),
            min_detail_fraction=t.blur_min_detail_fraction,
        ),
        exposure=assess_exposure(small, t.exposure),
        glare=assess_glare(
            small,
            t.glare,
            None
            if glare_region is None
            else scaled_region(
                (bgr.shape[0], bgr.shape[1]), glare_region, (small.shape[0], small.shape[1])
            ),
        ),
        noise=assess_noise(gray_full_crop, t.max_noise_sigma),
        analysis_scale=scale,
    )
