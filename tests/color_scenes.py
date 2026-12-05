"""Synthetic scenes for chart-free colour tests, rendered under known illuminants.

Scenes are built as *linear* sRGB reflectances, multiplied by a known light (a diagonal, or
a full 3x3 map such as a Bradford D65 -> A adaptation computed here by hand), then encoded
with the sRGB transfer function. The constants below are typed from the standards
independently of the library.
"""

from __future__ import annotations

import cv2
import numpy as np

# IEC 61966-2-1 sRGB primaries (linear RGB -> XYZ, D65), typed independently of the library.
SRGB_TO_XYZ = np.array(
    [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ]
)
# Bradford matrix (Lam 1985).
BFD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)
# CIE illuminant A white point, 2 degree observer, Y = 1 (CIE 15:2004).
XYZ_A = np.array([1.09850, 1.0, 0.35585])


def encode(lin: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 encoding, written out here (not the library's)."""
    x = np.clip(lin, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def decode(enc: np.ndarray) -> np.ndarray:
    return np.where(enc <= 0.04045, enc / 12.92, ((enc + 0.055) / 1.055) ** 2.4)


def to_image(lin_rgb: np.ndarray, depth: int = 8) -> np.ndarray:
    """Linear RGB -> encoded BGR uint8 / uint16."""
    full, dt = (255, np.uint8) if depth == 8 else (65535, np.uint16)
    return np.round(encode(lin_rgb)[..., ::-1] * full).astype(dt)


def from_image(img: np.ndarray) -> np.ndarray:
    """Encoded BGR uint8 / uint16 -> linear RGB."""
    full = 255.0 if img.dtype == np.uint8 else 65535.0
    return decode(img[..., ::-1].astype(np.float64) / full)


def symmetric_scene(seed: int = 0, tile: int = 96, margin: int = 8, block: int = 12) -> np.ndarray:
    """Linear-RGB reflectances whose per-channel statistics are *exactly* equal.

    One random tile of coloured blocks, placed three times with its channels rotated by
    0, 1 and 2, each on the same neutral margin. Every channel-wise statistic (mean,
    Minkowski norm, percentile, gradient norm) is then identical in R, G and B, so the
    assumptions of grey-world, white-patch, shades-of-grey and grey-edge all hold.
    """
    rng = np.random.default_rng(seed)
    n = tile // block
    small = rng.uniform(0.08, 0.85, (n, n, 3))
    t0 = cv2.resize(small, (tile, tile), interpolation=cv2.INTER_NEAREST)
    step = tile + 2 * margin
    canvas = np.full((step, 3 * step, 3), 0.3)
    for k in range(3):
        x0 = k * step + margin
        canvas[margin : margin + tile, x0 : x0 + tile] = np.roll(t0, k, axis=2)
    return canvas


def dominant_colour_scene(seed: int = 0, size: int = 160) -> np.ndarray:
    """Mostly green surfaces plus a white patch (6 % of the area) of reflectance 0.9.

    White-patch holds (the brightest surface is white); grey-world does not.
    """
    rng = np.random.default_rng(seed)
    n = size // 10
    small = np.stack(
        [
            rng.uniform(0.05, 0.2, (n, n)),
            rng.uniform(0.3, 0.6, (n, n)),
            rng.uniform(0.05, 0.25, (n, n)),
        ],
        axis=-1,
    )
    img = cv2.resize(small, (size, size), interpolation=cv2.INTER_NEAREST)
    img[10:50, 10:50] = 0.9
    return img


def single_colour_scene(seed: int = 1, size: int = 96) -> np.ndarray:
    """One hue with luminance texture: every method returns the hue, not the light."""
    rng = np.random.default_rng(seed)
    shade = cv2.resize(
        rng.uniform(0.3, 1.0, (size // 6, size // 6)), (size, size), interpolation=cv2.INTER_NEAREST
    )
    return shade[..., None] * np.array([0.6, 0.35, 0.15])


def bradford_rgb(src_xyz: np.ndarray, dst_xyz: np.ndarray) -> np.ndarray:
    """Linear-sRGB 3x3 (column convention) of the Bradford adaptation src -> dst white."""
    cat = np.linalg.inv(BFD) @ np.diag((BFD @ dst_xyz) / (BFD @ src_xyz)) @ BFD
    return np.linalg.inv(SRGB_TO_XYZ) @ cat @ SRGB_TO_XYZ


def d65_xyz() -> np.ndarray:
    return SRGB_TO_XYZ.sum(axis=1)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Recovery angular error, written out independently of the library."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = float(a @ b / (np.sqrt(a @ a) * np.sqrt(b @ b)))
    return float(np.degrees(np.arccos(min(1.0, max(-1.0, c)))))
