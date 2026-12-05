"""Synthetic test images with known ground truth (generated, never stored)."""

from __future__ import annotations

import cv2
import numpy as np


def detailed_texture(seed: int = 0, size: int = 512, block: int = 4) -> np.ndarray:
    """Gray uint8 texture of random ``block``-px squares in [40, 210]: lots of fine detail."""
    rng = np.random.default_rng(seed)
    n = size // block + 1
    small = rng.integers(40, 211, (n, n), dtype=np.uint8)
    out: np.ndarray = cv2.resize(small, (size, size), interpolation=cv2.INTER_NEAREST)
    return out


def detailed_bgr(seed: int = 0, size: int = 512) -> np.ndarray:
    g = detailed_texture(seed, size)
    return np.repeat(g[:, :, None], 3, axis=2)


def smooth_ramp(size: int = 512, lo: float = 30.0, hi: float = 220.0) -> np.ndarray:
    return np.tile(np.linspace(lo, hi, size, dtype=np.float32), (size, 1))


def add_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def disc_mask(shape: tuple[int, int], cx: int, cy: int, r: int) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    out: np.ndarray = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return out


# ---------------------------------------------------------------- planar scene with ground truth

from dataclasses import dataclass  # noqa: E402

from aiimagekit.color import ColorChart, bgr_u8_to_lab, lab_to_bgr_u8  # noqa: E402
from aiimagekit.geometry import MarkerLayout, camera_homography, render_marker  # noqa: E402
from aiimagekit.geometry.rectify import plane_to_output  # noqa: E402

PLANE_W, PLANE_H = 240.0, 180.0  # mm
CANVAS_S = 4.0  # canvas px per mm
MARKER_SIDE = 30.0
MARKER_CENTRES = {
    0: (25.0, 25.0),
    1: (120.0, 22.0),
    2: (215.0, 25.0),
    3: (25.0, 155.0),
    4: (120.0, 158.0),
    5: (215.0, 155.0),
}


def reference_chart() -> ColorChart:
    """24 patches: 6 neutrals + 18 seeded random in-gamut colours, 20 mm, 4 mm gap."""
    neutrals = [(L, 0.0, 0.0) for L in (96.0, 81.0, 66.0, 51.0, 36.0, 21.0)]
    rng = np.random.default_rng(42)
    rgb = rng.integers(40, 216, (18, 3)).astype(np.uint8)
    chroma = [tuple(float(v) for v in bgr_u8_to_lab(c[::-1])) for c in rgb]
    labs = neutrals + chroma
    return ColorChart.grid(
        "synthetic-24",
        labs,
        cols=6,
        patch_size=20.0,
        gap=4.0,  # type: ignore[arg-type]
        origin=(50.0, 44.0),
    )


def marker_layout() -> MarkerLayout:
    return MarkerLayout.from_centres(MARKER_CENTRES, MARKER_SIDE)


def render_plane(chart: ColorChart | None = None, markers: bool = True) -> np.ndarray:
    s = CANVAS_S
    canvas = np.full((round(PLANE_H * s), round(PLANE_W * s), 3), 150, np.uint8)
    if markers:
        for mid, (cx, cy) in MARKER_CENTRES.items():
            q = round((MARKER_SIDE / 2 + 6) * s)
            x0, y0 = round((cx) * s), round((cy) * s)
            canvas[y0 - q : y0 + q, x0 - q : x0 + q] = 255
            side = round(MARKER_SIDE * s)
            tl_x, tl_y = round((cx - MARKER_SIDE / 2) * s), round((cy - MARKER_SIDE / 2) * s)
            canvas[tl_y : tl_y + side, tl_x : tl_x + side] = render_marker(mid, side)[:, :, None]
    if chart is not None:
        colours = lab_to_bgr_u8(chart.reference_lab)
        for p, c in zip(chart.patches, colours, strict=True):
            x0 = round((p.center[0] - p.size / 2) * s)
            y0 = round((p.center[1] - p.size / 2) * s)
            n = round(p.size * s)
            canvas[y0 : y0 + n, x0 : x0 + n] = c
    return canvas


@dataclass(frozen=True)
class View:
    frame: np.ndarray
    plane_to_frame: np.ndarray


def view_plane(
    canvas: np.ndarray,
    rvec_deg: tuple[float, float, float] = (12.0, -8.0, 4.0),
    distance: float = 330.0,
    focal: float = 900.0,
    size: tuple[int, int] = (960, 720),
) -> View:
    """The plane seen by a pinhole camera looking at its centre: exact plane->frame map."""
    centre = np.array([[1, 0, -PLANE_W / 2], [0, 1, -PLANE_H / 2], [0, 0, 1.0]])
    h = (
        camera_homography(
            focal, (size[0] / 2 - 0.5, size[1] / 2 - 0.5), rvec_deg, (0.0, 0.0, distance)
        )
        @ centre
    )
    h = h / h[2, 2]
    m = h @ np.linalg.inv(plane_to_output(CANVAS_S))
    frame = cv2.warpPerspective(
        canvas,
        m,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(60, 60, 60),
    )
    return View(frame, h)


def distort_colours(
    bgr: np.ndarray,
    matrix: np.ndarray,
    falloff: float = 0.0,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Linear-RGB colour transform + radial light falloff + noise, re-encoded to uint8."""
    from aiimagekit.color import srgb_decode_u8, srgb_encode

    lin = srgb_decode_u8(bgr[..., ::-1]) @ np.asarray(matrix).T
    if falloff:
        h, w = bgr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        lin = lin * (1.0 - falloff * r2 / 2.0)[..., None]
    out = srgb_encode(lin)[..., ::-1] * 255.0
    if noise:
        out = out + np.random.default_rng(seed).normal(0, noise, out.shape)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
