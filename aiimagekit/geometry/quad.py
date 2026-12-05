"""Find a dominant quadrilateral (board, sheet, card) and order its corners.

Approach: Otsu-threshold the smoothed gray image in both polarities, keep the largest external
contour that simplifies to a convex quadrilateral covering at least ``min_area_fraction`` of
the frame and not touching the border, then refine every corner as the intersection of lines
fitted (total least squares) to the contour points along the two adjacent sides, each moved
half a pixel outwards (contour points are object-pixel centres, not the edge itself). Works for an
object that contrasts with its background; it is not a general document detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..core.types import FloatArray, as_bgr, to_gray


def order_corners(pts: npt.ArrayLike) -> FloatArray:
    """Order 4 points as TL, TR, BR, BL (image coordinates, y down) by angle around the centre."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    ring = p[np.argsort(ang)]  # clockwise on screen, starting near -180 deg (left)
    start = int(np.argmin(ring.sum(axis=1)))  # TL has the smallest x + y
    out: FloatArray = np.roll(ring, -start, axis=0)
    return out


Line = tuple[FloatArray, FloatArray]  # (point, unit direction)


def _side_line(points: FloatArray, a: FloatArray, b: FloatArray) -> Line | None:
    """(point, unit direction) of the TLS line through contour points near segment a-b."""
    ab = b - a
    length = float(np.hypot(*ab))
    if length < 8:
        return None
    u = ab / length
    rel = points - a
    t = rel @ u
    d = np.abs(rel @ np.array([-u[1], u[0]]))
    sel = points[(t > 0.1 * length) & (t < 0.9 * length) & (d < max(2.0, 0.015 * length))]
    if len(sel) < 6:
        return None
    centre = sel.mean(axis=0)
    _, _, vt = np.linalg.svd(sel - centre, full_matrices=False)
    return centre, vt[0]


def _push_out(
    line: tuple[FloatArray, FloatArray], centre: FloatArray, dist: float
) -> tuple[FloatArray, FloatArray]:
    p, u = line
    n = np.array([-u[1], u[0]])
    if float((p - centre) @ n) < 0:
        n = -n
    return p + dist * n, u


def _intersect(l1: Line, l2: Line) -> FloatArray | None:
    (p, r), (q, s) = l1, l2
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
    out: FloatArray = p + t * r
    return out


@dataclass(frozen=True)
class QuadDetection:
    corners: FloatArray  # (4, 2) TL TR BR BL, image px
    area_fraction: float
    refined: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "corners": np.round(self.corners, 3).tolist(),
            "area_fraction": round(self.area_fraction, 6),
            "refined": self.refined,
        }


def detect_quad(
    image: npt.NDArray[np.uint8], min_area_fraction: float = 0.05
) -> QuadDetection | None:
    bgr = as_bgr(image)
    gray = cv2.GaussianBlur(to_gray(bgr), (5, 5), 0)
    h, w = gray.shape
    best: tuple[float, npt.NDArray[Any]] | None = None
    for flag in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, mask = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_fraction * h * w:
                continue
            x, y, cw, ch = cv2.boundingRect(cnt)
            if x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1:
                continue  # touches the frame: background region, not an object
            if best is None or area > best[0]:
                best = (area, cnt)
    if best is None:
        return None
    area, cnt = best
    peri = cv2.arcLength(cnt, True)
    approx = None
    for eps in (0.01, 0.02, 0.035, 0.05):
        a = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(a) == 4 and cv2.isContourConvex(a):
            approx = a.reshape(4, 2).astype(np.float64)
            break
    if approx is None:
        return None
    rough = order_corners(approx)
    pts = cnt.reshape(-1, 2).astype(np.float64)
    lines = [_side_line(pts, rough[i], rough[(i + 1) % 4]) for i in range(4)]
    # Contour points are centres of the outermost object pixels, on average half a pixel
    # inside the true edge: move every side line 0.5 px away from the quad centre.
    centre = rough.mean(axis=0)
    lines = [None if ln is None else _push_out(ln, centre, 0.5) for ln in lines]
    refined_pts: list[FloatArray] = []
    fitted = [ln for ln in lines if ln is not None]
    if len(fitted) == 4:
        for i in range(4):
            c = _intersect(fitted[i - 1], fitted[i])
            if c is None or np.hypot(*(c - rough[i])) > 0.05 * np.sqrt(area):
                break
            refined_pts.append(c)
    refined = len(refined_pts) == 4
    corners = np.array(refined_pts) if refined else rough
    return QuadDetection(corners, area / (h * w), refined)
