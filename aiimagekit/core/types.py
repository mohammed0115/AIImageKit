"""Shared types: image array aliases, verdicts and a measured value with its threshold."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from .exceptions import InvalidImageError, InvalidParameterError

#: uint8 image, H x W x 3, channel order B, G, R (OpenCV convention, used inside the library).
BGRImage = npt.NDArray[np.uint8]
#: uint8 image, H x W x 3, channel order R, G, B (Pillow / display convention). Same static
#: type as ``BGRImage``: the alias names the channel order, numpy typing cannot check it.
RGBImage = npt.NDArray[np.uint8]
#: uint8 image, H x W.
GrayImage = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
#: An image region: a boolean mask of the image's height x width, or ``(x, y, width, height)``
#: in pixels.
Region = BoolArray | tuple[int, int, int, int]


def region_mask(shape: tuple[int, int], region: Region) -> BoolArray:
    """Boolean mask of ``shape`` for a region (a rectangle is clipped to the image)."""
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


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_MEASURED = "not_measured"


def worst(*verdicts: Verdict) -> Verdict:
    """FAIL beats NOT_MEASURED beats PASS. No verdicts at all is NOT_MEASURED."""
    if Verdict.FAIL in verdicts:
        return Verdict.FAIL
    if not verdicts or Verdict.NOT_MEASURED in verdicts:
        return Verdict.NOT_MEASURED
    return Verdict.PASS


def advisory(verdict: Verdict) -> Verdict:
    """What an advisory check contributes to a combined verdict.

    Advisory checks report a failure as a WARNING finding, so their FAIL does not make a
    section or the overall verdict fail (it counts as PASS there; the check's own verdict still
    says ``fail``). NOT_MEASURED is kept: a check that could not be judged is never a pass.
    """
    return Verdict.PASS if verdict is Verdict.FAIL else verdict


@dataclass(frozen=True)
class Measurement:
    """A number, the limit it was judged against, and the verdict.

    ``higher_is_worse`` says which side of the limit fails. ``value is None`` means the
    measurement could not be made, and the verdict is then always NOT_MEASURED.
    """

    name: str
    value: float | None
    limit: float
    higher_is_worse: bool = True
    unit: str = ""

    @property
    def verdict(self) -> Verdict:
        if self.value is None:
            return Verdict.NOT_MEASURED
        ok = self.value <= self.limit if self.higher_is_worse else self.value >= self.limit
        return Verdict.PASS if ok else Verdict.FAIL

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": None if self.value is None else round(float(self.value), 6),
            "limit": float(self.limit),
            "comparison": "<=" if self.higher_is_worse else ">=",
            "unit": self.unit,
            "verdict": self.verdict.value,
        }


def as_bgr(image: npt.NDArray[Any]) -> BGRImage:
    """Validate an in-memory image and return it as contiguous uint8 BGR (gray is expanded)."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise InvalidImageError(f"expected uint8 image, got {arr.dtype}")
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise InvalidImageError(f"expected H x W x 3 (BGR) or H x W image, got shape {arr.shape}")
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise InvalidImageError(f"image too small for analysis: {arr.shape[:2]}")
    return np.ascontiguousarray(arr)


def to_gray(bgr: BGRImage) -> GrayImage:
    """Rec.601 luma as OpenCV computes it (``COLOR_BGR2GRAY``)."""
    out: GrayImage = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    return out


def as_gray(image: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """A 2-D image unchanged; an H x W x 3 uint8 BGR image as its luma (``to_gray``).

    Lets the single-channel checks (blur, noise) take the same colour input as the others.
    """
    arr = np.asarray(image)
    if arr.ndim == 3:
        return to_gray(as_bgr(arr))
    if arr.ndim != 2:
        raise InvalidImageError(f"expected H x W or H x W x 3 image, got shape {arr.shape}")
    return arr
