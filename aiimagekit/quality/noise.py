"""Additive noise level, Immerkaer's fast estimator.

J. Immerkaer, "Fast Noise Variance Estimation", CVIU 64(2), 1996: convolve with the
difference of two Laplacians ``M = [[1,-2,1],[-2,4,-2],[1,-2,1]]``, which cancels smooth image
structure up to second order, then

    sigma = sqrt(pi / 2) * sum(|I * M|) / (6 * (W - 2) * (H - 2)).

Texture and edges leak into the estimate. With ``exclude_edges`` the pixels with the strongest
Sobel gradient (top ``edge_quantile``) are left out, a simple form of the edge-excluding
refinement of Tai & Yang (2008); on pure noise that drops ~0-5 % of the estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..core.exceptions import InvalidParameterError
from ..core.types import GrayImage, Measurement, Verdict, as_gray

_M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def immerkaer_sigma(
    gray: GrayImage, *, exclude_edges: bool = False, edge_quantile: float = 0.1
) -> float:
    """Noise standard deviation in grey levels (0-255 scale)."""
    if not 0.0 <= edge_quantile < 1.0:
        raise InvalidParameterError("edge_quantile must be in [0, 1)")
    g = np.asarray(as_gray(gray), dtype=np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        raise InvalidParameterError("image too small for noise estimation")
    resp = np.abs(cv2.filter2D(g, cv2.CV_32F, _M))[1:-1, 1:-1]
    if exclude_edges and edge_quantile > 0:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1]
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1]
        mag = np.hypot(gx, gy)
        keep = mag <= np.quantile(mag, 1.0 - edge_quantile)
        resp = resp[keep]
    if resp.size == 0:
        return 0.0
    return float(math.sqrt(math.pi / 2) * resp.sum(dtype=np.float64) / (6.0 * resp.size))


@dataclass(frozen=True)
class NoiseReport:
    sigma: Measurement

    @property
    def verdict(self) -> Verdict:
        return self.sigma.verdict

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict.value, "sigma": self.sigma.to_dict()}


def assess_noise(
    gray: GrayImage, max_sigma: float = 6.0, *, exclude_edges: bool = True
) -> NoiseReport:
    if max_sigma <= 0:
        raise InvalidParameterError("max_sigma must be positive")
    sigma = immerkaer_sigma(gray, exclude_edges=exclude_edges)
    return NoiseReport(Measurement("noise.sigma", sigma, max_sigma, True, "grey levels"))
