"""All image-quality checks in one call."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidParameterError
from ..core.types import Verdict, advisory, as_bgr, to_gray, worst
from ._common import centre_crop, downscale
from .blur import DEFAULT_REBLUR_SIGMA, BlurReport, assess_blur
from .exposure import ExposureReport, ExposureThresholds, assess_exposure
from .glare import GlareReport, GlareThresholds, assess_glare
from .noise import NoiseReport, assess_noise


@dataclass(frozen=True)
class QualityThresholds:
    """Every limit used by ``assess_quality``. Defaults are provisional (docs/DECISION_LOG.md)."""

    analysis_side: int = 1024  # blur/exposure/glare run on the image shrunk to this long side
    noise_crop: int = 1024  # noise runs at full resolution on a centre crop this size
    max_blur_score: float = 0.5
    blur_reblur_sigma: float = DEFAULT_REBLUR_SIGMA
    exposure: ExposureThresholds = field(default_factory=ExposureThresholds)
    glare: GlareThresholds = field(default_factory=GlareThresholds)
    max_noise_sigma: float = 6.0

    def __post_init__(self) -> None:
        if self.analysis_side < 64 or self.noise_crop < 64:
            raise InvalidParameterError("analysis_side and noise_crop must be >= 64")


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
    image: npt.NDArray[np.uint8], thresholds: QualityThresholds | None = None
) -> QualityReport:
    """Blur, exposure, glare and noise of a uint8 BGR (or gray) image."""
    t = thresholds or QualityThresholds()
    bgr = as_bgr(image)
    small, scale = downscale(bgr, t.analysis_side)
    gray_small = to_gray(small)
    gray_full_crop = to_gray(np.ascontiguousarray(centre_crop(bgr, t.noise_crop)))
    return QualityReport(
        blur=assess_blur(gray_small, t.max_blur_score, t.blur_reblur_sigma),
        exposure=assess_exposure(small, t.exposure),
        glare=assess_glare(small, t.glare),
        noise=assess_noise(gray_full_crop, t.max_noise_sigma),
        analysis_scale=scale,
    )
