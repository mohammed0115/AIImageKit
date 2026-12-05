"""sRGB <-> CIE XYZ <-> CIELAB (D65, 2 degree observer).

sRGB transfer function and primaries: IEC 61966-2-1:1999. CIELAB: CIE 15:2004. Lab is
computed relative to the D65 white of sRGB (no chromatic adaptation), so sRGB white maps to
L*=100, a*=b*=0 exactly. All functions work on arrays of shape (..., 3).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..core.types import FloatArray

# sRGB (linear) -> XYZ, D65, IEC 61966-2-1.
_RGB2XYZ = np.array(
    [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ]
)
_XYZ2RGB = np.linalg.inv(_RGB2XYZ)
#: Linear sRGB -> CIE XYZ (D65) and its inverse, column-vector convention (``M @ rgb``).
RGB_TO_XYZ: FloatArray = _RGB2XYZ.copy()
XYZ_TO_RGB: FloatArray = _XYZ2RGB.copy()
#: White point used for Lab: XYZ of sRGB (1, 1, 1), i.e. D65 as the matrix rows sum.
WHITE_D65: FloatArray = _RGB2XYZ.sum(axis=1)

_EPS = (6.0 / 29.0) ** 3
_KAPPA_INV = 1.0 / (3.0 * (6.0 / 29.0) ** 2)


def srgb_decode(v: npt.ArrayLike) -> FloatArray:
    """Encoded sRGB in [0, 1] -> linear light."""
    x = np.asarray(v, dtype=np.float64)
    out: FloatArray = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return out


_DECODE_LUT: FloatArray = srgb_decode(np.arange(256) / 255.0)


def srgb_decode_u8(v: npt.NDArray[np.uint8]) -> FloatArray:
    """Exact ``srgb_decode(v / 255)`` for uint8 input, via a 256-entry table."""
    out: FloatArray = _DECODE_LUT[np.asarray(v, dtype=np.uint8)]
    return out


def srgb_encode(v: npt.ArrayLike) -> FloatArray:
    """Linear light -> encoded sRGB in [0, 1] (input clipped to [0, 1])."""
    x = np.clip(np.asarray(v, dtype=np.float64), 0.0, 1.0)
    out: FloatArray = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1.0 / 2.4) - 0.055)
    return out


def linear_rgb_to_lab(rgb_lin: npt.ArrayLike) -> FloatArray:
    xyz = np.asarray(rgb_lin, dtype=np.float64) @ _RGB2XYZ.T
    t = xyz / WHITE_D65
    f = np.where(t > _EPS, np.cbrt(t), t * _KAPPA_INV + 4.0 / 29.0)
    lab: FloatArray = np.stack(
        [
            116.0 * f[..., 1] - 16.0,
            500.0 * (f[..., 0] - f[..., 1]),
            200.0 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )
    return lab


def lab_to_linear_rgb(lab: npt.ArrayLike) -> FloatArray:
    """Lab -> linear sRGB (not clipped: out-of-gamut colours give values outside [0, 1])."""
    lab_a = np.asarray(lab, dtype=np.float64)
    fy = (lab_a[..., 0] + 16.0) / 116.0
    fx = fy + lab_a[..., 1] / 500.0
    fz = fy - lab_a[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    t = np.where(f > 6.0 / 29.0, f**3, (f - 4.0 / 29.0) / _KAPPA_INV)
    out: FloatArray = (t * WHITE_D65) @ _XYZ2RGB.T
    return out


def bgr_u8_to_lab(bgr: npt.ArrayLike) -> FloatArray:
    """uint8 (or float 0-255) BGR -> Lab."""
    arr = np.asarray(bgr)
    if arr.dtype == np.uint8:
        return linear_rgb_to_lab(srgb_decode_u8(arr[..., ::-1]))
    return linear_rgb_to_lab(srgb_decode(arr.astype(np.float64)[..., ::-1] / 255.0))


def lab_to_bgr_u8(lab: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    """Lab -> uint8 BGR (gamut-clipped, rounded)."""
    rgb = srgb_encode(lab_to_linear_rgb(lab))
    out: npt.NDArray[np.uint8] = np.round(rgb[..., ::-1] * 255.0).astype(np.uint8)
    return out


def lab_to_hex(lab: npt.ArrayLike) -> str:
    """'#RRGGBB' for one Lab colour (gamut-clipped)."""
    b, g, r = (int(v) for v in lab_to_bgr_u8(np.asarray(lab, dtype=np.float64).reshape(3)))
    return f"#{r:02X}{g:02X}{b:02X}"
