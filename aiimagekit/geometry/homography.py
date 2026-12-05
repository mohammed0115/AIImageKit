"""Planar homography helpers (3x3, maps plane points to image pixels unless stated)."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import DetectionError, InvalidParameterError
from ..core.types import FloatArray


def apply_homography(h: npt.ArrayLike, pts: npt.ArrayLike) -> FloatArray:
    """Map (N, 2) points through a 3x3 homography (points at infinity become inf/nan)."""
    hm = np.asarray(h, dtype=np.float64)
    if hm.shape != (3, 3):
        raise InvalidParameterError("homography must be 3x3")
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    q = np.hstack([p, np.ones((len(p), 1))]) @ hm.T
    with np.errstate(divide="ignore", invalid="ignore"):
        out: FloatArray = q[:, :2] / q[:, 2:3]
    return out


def normalise(h: npt.ArrayLike) -> FloatArray:
    hm = np.asarray(h, dtype=np.float64)
    if abs(hm[2, 2]) < 1e-12:
        raise InvalidParameterError("cannot normalise a homography with h33 == 0")
    out: FloatArray = hm / hm[2, 2]
    return out


def fit_homography(
    src: npt.ArrayLike, dst: npt.ArrayLike, ransac_px: float | None = None
) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Homography src -> dst from >= 4 point pairs (least squares, or RANSAC when given)."""
    s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(s) < 4 or len(s) != len(d):
        raise InvalidParameterError("need >= 4 matching point pairs")
    if ransac_px is None:
        h, mask = cv2.findHomography(s, d, 0)
    else:
        h, mask = cv2.findHomography(s, d, cv2.RANSAC, ransac_px, maxIters=2000, confidence=0.999)
    if h is None:
        raise DetectionError("degenerate point configuration: no homography")
    inl = np.ones(len(s), dtype=bool) if mask is None else mask.ravel().astype(bool)
    return normalise(h), inl


def reprojection_errors(h: npt.ArrayLike, src: npt.ArrayLike, dst: npt.ArrayLike) -> FloatArray:
    """Euclidean distance between ``H(src)`` and ``dst`` per point (dst units)."""
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    out: FloatArray = np.linalg.norm(apply_homography(h, src) - d, axis=1)
    return out


def local_scale(h: npt.ArrayLike, pts: npt.ArrayLike) -> FloatArray:
    """Image pixels per plane unit at plane points: sqrt(|det J|) of the mapping."""
    hm = np.asarray(h, dtype=np.float64)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    num_u = hm[0, 0] * x + hm[0, 1] * y + hm[0, 2]
    num_v = hm[1, 0] * x + hm[1, 1] * y + hm[1, 2]
    w = hm[2, 0] * x + hm[2, 1] * y + hm[2, 2]
    # d(u)/d(x) = (h00 * w - h20 * num_u) / w^2, etc.
    j00 = (hm[0, 0] * w - hm[2, 0] * num_u) / w**2
    j01 = (hm[0, 1] * w - hm[2, 1] * num_u) / w**2
    j10 = (hm[1, 0] * w - hm[2, 0] * num_v) / w**2
    j11 = (hm[1, 1] * w - hm[2, 1] * num_v) / w**2
    out: FloatArray = np.sqrt(np.abs(j00 * j11 - j01 * j10))
    return out


def camera_homography(
    focal_px: float,
    principal: tuple[float, float],
    rvec_deg: tuple[float, float, float],
    tvec: tuple[float, float, float],
) -> FloatArray:
    """Plane (z = 0) -> image homography of a pinhole camera: K [r1 r2 t].

    ``rvec_deg`` is a Rodrigues rotation vector in degrees, ``tvec`` the plane origin in
    camera coordinates. Used to synthesise views with exactly known geometry.
    """
    k = np.array([[focal_px, 0, principal[0]], [0, focal_px, principal[1]], [0, 0, 1.0]])
    rot, _ = cv2.Rodrigues(np.radians(np.asarray(rvec_deg, dtype=np.float64)))
    h = k @ np.column_stack([rot[:, 0], rot[:, 1], np.asarray(tvec, dtype=np.float64)])
    return normalise(h)
