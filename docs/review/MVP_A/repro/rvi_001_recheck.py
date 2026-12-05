"""RVI-001 re-check on the fix tree. Oracle: OpenCV Laplacian variance falls with sigma.

A reversal is a default PASS after an earlier FAIL as Gaussian sigma rises.
The documented exception is a 3-px checker (limitations L1).
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/mohammed/.cache/aii-rev2")

import aiimagekit
from aiimagekit.quality.blur import assess_blur, laplacian_variance

SIGMAS = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 3.0, 4.0, 6.0, 8.0)


def checker(cell: int, n: int = 96, lo: int = 0, hi: int = 255) -> np.ndarray:
    return np.where((np.indices((n, n)).sum(axis=0) // cell) % 2 == 0, hi, lo).astype(np.uint8)


def sine(period: int, n: int = 96, amp: int = 127) -> np.ndarray:
    x = np.arange(n)
    wave = 128 + amp * np.sin(2 * np.pi * x / period)
    return np.broadcast_to(wave.astype(np.uint8), (n, n)).copy()


def blocks(cell: int = 8, n: int = 96) -> np.ndarray:
    rng = np.random.default_rng(1)
    g = (n + cell - 1) // cell
    vals = rng.integers(0, 256, size=(g, g), dtype=np.uint8)
    return np.repeat(np.repeat(vals, cell, axis=0), cell, axis=1)[:n, :n]


def noise(n: int = 96, seed: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(n, n), dtype=np.uint8)


def pink(n: int = 96) -> np.ndarray:
    rng = np.random.default_rng(3)
    spec = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    freq = np.fft.fftfreq(n)
    fy, fx = np.meshgrid(freq, freq, indexing="ij")
    radius = np.hypot(fx, fy)
    radius[0, 0] = 1.0
    field = np.fft.ifft2(spec / radius).real
    field = (field - field.min()) / (field.max() - field.min())
    return (field * 255).astype(np.uint8)


def sweep(name: str, sharp: np.ndarray) -> None:
    seen_fail = False
    reversals: list[str] = []
    parts: list[str] = []
    for sigma in SIGMAS:
        img = sharp if sigma == 0 else cv2.GaussianBlur(sharp, (0, 0), sigma)
        report = assess_blur(img)
        score = report.score.value
        verdict = report.verdict.value
        text = "none" if score is None else f"{score:.3f}"
        parts.append(f"{sigma:g}:{text}/{verdict[0]}")
        if verdict == "fail":
            seen_fail = True
        elif verdict == "pass" and seen_fail:
            reversals.append(f"{sigma:g}")
    print(name, " ".join(parts))
    print(f"  REVERSAL {name} {reversals or 'none'}")


def main() -> None:
    print("FILE", aiimagekit.__file__)
    sharp = checker(4)
    print("OLD4 lap", " ".join(
        f"{s:g}:{laplacian_variance(sharp if s == 0 else cv2.GaussianBlur(sharp, (0, 0), s)):.0f}"
        for s in (0.0, 1.2, 3.0, 6.0)
    ))
    sweep("cell4", checker(4))
    sweep("cell3", checker(3))
    sweep("cell2", checker(2))
    sweep("cell8", checker(8))
    sweep("low30", checker(8, lo=80, hi=160))
    sweep("sine16", sine(16))
    sweep("sine8", sine(8))
    sweep("sine6", sine(6))
    sweep("blocks", blocks())
    sweep("noise", noise())
    sweep("pink", pink())
    sweep("u16", (noise().astype(np.uint16) * 200))
    # motion, not defocus: horizontal box, should not be called sharp
    mot = noise()
    kernel = np.zeros((1, 15), np.float32)
    kernel[0, :] = 1 / 15
    moved = cv2.filter2D(mot, -1, kernel)
    report = assess_blur(moved)
    print("MOTION15", None if report.score.value is None else round(report.score.value, 3), report.verdict.value, report.worst_direction_deg)


if __name__ == "__main__":
    main()
