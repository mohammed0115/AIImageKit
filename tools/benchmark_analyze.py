#!/usr/bin/env python3
"""Reproducible timing of ``analyze`` on generated images (no files are read or written).

python tools/benchmark_analyze.py                  # 12 MP, quality only, 5 runs
python tools/benchmark_analyze.py --mp 24 --runs 3 --jpeg --threads 1

Prints the environment (Python, numpy, OpenCV, Pillow, CPU count, OpenCV threads), then the
median, minimum and maximum wall time per configuration. The image is a seeded random
texture with smooth shading, so every run sees the same pixels. ``--jpeg`` times the full
path from encoded bytes (sniffing, decoding, EXIF/ICC handling) instead of an array.
"""

from __future__ import annotations

import argparse
import io
import os
import platform
import statistics
import time

import cv2
import numpy as np
import PIL
from PIL import Image

import aiimagekit as aik


def make_image(megapixels: float, seed: int = 0) -> np.ndarray:
    """uint8 BGR, 4:3, seeded texture (8 px blocks) over smooth shading."""
    h = round((megapixels * 1e6 * 3 / 4) ** 0.5)
    w = round(h * 4 / 3)
    rng = np.random.default_rng(seed)
    blocks = rng.integers(40, 216, size=(h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    tex = np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1)[:h, :w]
    yy = np.linspace(0.8, 1.1, h, dtype=np.float32)[:, None, None]
    return np.clip(tex.astype(np.float32) * yy, 0, 255).astype(np.uint8)


def time_runs(fn: object, runs: int) -> list[float]:
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()  # type: ignore[operator]
        out.append(time.perf_counter() - t0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mp", type=float, default=12.0, help="megapixels (default 12)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--jpeg", action="store_true", help="time analyze on JPEG bytes")
    ap.add_argument("--threads", type=int, default=None, help="cv2.setNumThreads value")
    a = ap.parse_args()
    if a.threads is not None:
        cv2.setNumThreads(a.threads)
    img = make_image(a.mp)
    print(
        f"python {platform.python_version()}, numpy {np.__version__}, opencv {cv2.__version__}, "
        f"pillow {PIL.__version__}, aiimagekit {aik.__version__}"
    )
    print(
        f"{platform.machine()} {platform.system()}, cpus {os.cpu_count()}, "
        f"opencv threads {cv2.getNumThreads()}"
    )
    print(f"image {img.shape[1]} x {img.shape[0]} ({img.shape[0] * img.shape[1] / 1e6:.1f} MP)")
    source: object = img
    if a.jpeg:
        buf = io.BytesIO()
        Image.fromarray(img[:, :, ::-1]).save(buf, format="JPEG", quality=90)
        source = buf.getvalue()
        print(f"JPEG q90, {len(buf.getvalue()) / 1e6:.1f} MB")
    configs = {
        "quality only (default)": aik.AnalysisConfig(),
        "quality + white balance": aik.AnalysisConfig(white_balance=aik.WhiteBalanceSettings()),
    }
    aik.analyze(source, configs["quality only (default)"])  # warm-up (imports, caches)
    for name, cfg in configs.items():
        t = time_runs(lambda cfg=cfg: aik.analyze(source, cfg), a.runs)
        print(
            f"{name:26} median {statistics.median(t):.3f} s  "
            f"min {min(t):.3f}  max {max(t):.3f}  ({a.runs} runs)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
