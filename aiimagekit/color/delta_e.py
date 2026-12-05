"""Colour differences: CIE76 and CIEDE2000.

CIEDE2000 follows G. Sharma, W. Wu, E. N. Dalal, "The CIEDE2000 Color-Difference Formula:
Implementation Notes, Supplementary Test Data, and Mathematical Observations", Color Research
& Application 30(1), 2005, equations (1)-(17), with kL = kC = kH = 1 by default.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..core.types import FloatArray

_POW25_7 = 25.0**7


def delta_e_76(lab1: npt.ArrayLike, lab2: npt.ArrayLike) -> FloatArray:
    d = np.asarray(lab1, dtype=np.float64) - np.asarray(lab2, dtype=np.float64)
    out: FloatArray = np.sqrt((d**2).sum(axis=-1))
    return out


def delta_e_2000(
    lab1: npt.ArrayLike,
    lab2: npt.ArrayLike,
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> FloatArray:
    """CIEDE2000 between two Lab arrays of shape (..., 3) (broadcasting)."""
    x1 = np.asarray(lab1, dtype=np.float64)
    x2 = np.asarray(lab2, dtype=np.float64)
    l_1, a_1, b_1 = x1[..., 0], x1[..., 1], x1[..., 2]
    l_2, a_2, b_2 = x2[..., 0], x2[..., 1], x2[..., 2]

    # (2)-(6): a' with the G correction, C', h' in degrees [0, 360)
    c_mean7 = ((np.hypot(a_1, b_1) + np.hypot(a_2, b_2)) / 2.0) ** 7
    g = 0.5 * (1.0 - np.sqrt(c_mean7 / (c_mean7 + _POW25_7)))
    ap_1, ap_2 = a_1 * (1.0 + g), a_2 * (1.0 + g)
    cp_1, cp_2 = np.hypot(ap_1, b_1), np.hypot(ap_2, b_2)
    hp_1 = np.where(cp_1 == 0, 0.0, np.degrees(np.arctan2(b_1, ap_1)) % 360.0)
    hp_2 = np.where(cp_2 == 0, 0.0, np.degrees(np.arctan2(b_2, ap_2)) % 360.0)

    # (8)-(10): differences
    d_lp = l_2 - l_1
    d_cp = cp_2 - cp_1
    zero_c = (cp_1 * cp_2) == 0
    dh = hp_2 - hp_1
    dh = np.where(dh > 180.0, dh - 360.0, dh)
    dh = np.where(dh < -180.0, dh + 360.0, dh)
    dh = np.where(zero_c, 0.0, dh)
    d_hp = 2.0 * np.sqrt(cp_1 * cp_2) * np.sin(np.radians(dh) / 2.0)

    # (12)-(14): means
    lp_bar = (l_1 + l_2) / 2.0
    cp_bar = (cp_1 + cp_2) / 2.0
    h_sum = hp_1 + hp_2
    far = np.abs(hp_1 - hp_2) > 180.0
    hp_bar = np.where(far & (h_sum < 360.0), (h_sum + 360.0) / 2.0, h_sum / 2.0)
    hp_bar = np.where(far & (h_sum >= 360.0), (h_sum - 360.0) / 2.0, hp_bar)
    hp_bar = np.where(zero_c, h_sum, hp_bar)

    # (15)-(17): weights and rotation term
    t = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    cp_bar7 = cp_bar**7
    r_c = 2.0 * np.sqrt(cp_bar7 / (cp_bar7 + _POW25_7))
    s_l = 1.0 + 0.015 * (lp_bar - 50.0) ** 2 / np.sqrt(20.0 + (lp_bar - 50.0) ** 2)
    s_c = 1.0 + 0.045 * cp_bar
    s_h = 1.0 + 0.015 * cp_bar * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    tl = d_lp / (k_l * s_l)
    tc = d_cp / (k_c * s_c)
    th = d_hp / (k_h * s_h)
    out: FloatArray = np.sqrt(tl**2 + tc**2 + th**2 + r_t * tc * th)
    return out
