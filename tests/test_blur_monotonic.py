"""Blur verdict versus Gaussian sigma (RVI-001).

Oracles: the blur is applied by construction (``cv2.GaussianBlur`` with a known sigma), so a
larger sigma is never sharper; the variance of the Laplacian (OpenCV) confirms the detail
collapses; flatness is checked directly on the pixels (0.1-99.9 % grey range).
Textures: diagonal stripes ("checker" of the review repro) and a true checkerboard at
several periods (blocks of 4 and 8 px; 3-px blocks are the documented limit, see below),
uniform random noise, a 1/f (natural-like) field, text-like strokes and the 4-px block
texture; each also at 30 % contrast, where 8-bit quantisation sets in early.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from aiimagekit.core import Verdict
from aiimagekit.quality import assess_blur, laplacian_variance, reblur_directions, reblur_score
from aiimagekit.quality.blur import DEFAULT_REBLUR_SIGMA

from .synth import detailed_texture

SIZE = 256
SIGMAS = [round(0.25 * i, 2) for i in range(33)]  # 0 .. 8


def _stripes(period: int, n: int = SIZE) -> np.ndarray:
    out: np.ndarray = (np.indices((n, n)).sum(axis=0) // period % 2).astype(np.uint8) * 255
    return out


def _checkerboard(block: int, n: int = SIZE) -> np.ndarray:
    yy, xx = np.indices((n, n))
    out: np.ndarray = ((yy // block + xx // block) % 2).astype(np.uint8) * 255
    return out


def _noise(n: int = SIZE) -> np.ndarray:
    out: np.ndarray = np.random.default_rng(0).integers(0, 256, (n, n)).astype(np.uint8)
    return out


def _one_over_f(n: int = SIZE) -> np.ndarray:
    """Random phase, amplitude ~ 1/|f|: the spectrum of natural scenes."""
    rng = np.random.default_rng(1)
    f = np.fft.fftfreq(n)
    r = np.hypot(*np.meshgrid(f, f))
    r[0, 0] = 1.0
    spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / r
    spec[0, 0] = 0.0
    x = np.real(np.fft.ifft2(spec))
    x = (x - x.min()) / (x.max() - x.min())
    out: np.ndarray = np.round(x * 255).astype(np.uint8)
    return out


def _text(n: int = SIZE) -> np.ndarray:
    """Dark 1-px strokes (Hershey letters) on a light page."""
    img = np.full((n, n), 235, np.uint8)
    rng = np.random.default_rng(2)
    for row in range(12, n - 8, 16):
        for x in range(4, n - 12, 10):
            ch = chr(int(rng.integers(65, 91)))
            cv2.putText(img, ch, (x, row), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 20, 1, cv2.LINE_8)
    return img


TEXTURES = {
    "stripes2": lambda: _stripes(2),
    "stripes4": lambda: _stripes(4),
    "stripes8": lambda: _stripes(8),
    "checker4": lambda: _checkerboard(4),
    "checker8": lambda: _checkerboard(8),
    "noise": _noise,
    "one_over_f": _one_over_f,
    "text": _text,
    "blocks4": lambda: detailed_texture(1, SIZE),
}


def _contrast(img: np.ndarray, c: float) -> np.ndarray:
    out: np.ndarray = np.round(128 + (img.astype(np.float32) - 128) * c).astype(np.uint8)
    return out


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    out: np.ndarray = img if sigma == 0 else cv2.GaussianBlur(img, (0, 0), sigma)
    return out


def _is_flat(img: np.ndarray) -> bool:
    lo, hi = np.percentile(img, [0.1, 99.9])
    return bool(hi - lo < 3)


@pytest.mark.parametrize("contrast", [1.0, 0.3])
@pytest.mark.parametrize("name", list(TEXTURES))
def test_blur_verdict_is_monotone_in_gaussian_sigma(name: str, contrast: float) -> None:
    sharp = _contrast(TEXTURES[name](), contrast)
    images = [_blur(sharp, s) for s in SIGMAS]
    reports = [assess_blur(img) for img in images]
    verdicts = [r.verdict for r in reports]
    assert verdicts[0] is Verdict.PASS, verdicts[:2]
    assert verdicts[1] is Verdict.PASS, verdicts[:2]
    first_bad = next(i for i, v in enumerate(verdicts) if v is not Verdict.PASS)
    assert all(v is not Verdict.PASS for v in verdicts[first_bad:]), list(
        zip(SIGMAS, verdicts, strict=True)
    )
    for s, img, rep in zip(SIGMAS, images, reports, strict=True):
        if s < 1.5:
            continue
        # flat images are not judged; everything else blurred by sigma >= 1.5 fails
        expected = Verdict.NOT_MEASURED if _is_flat(img) else Verdict.FAIL
        assert rep.verdict is expected, (s, rep.score.value)
        if rep.score.value is not None:
            assert rep.score.value >= 0.5, (s, rep.score.value)
    assert laplacian_variance(images[-1]) < 0.01 * laplacian_variance(sharp)


def test_review_repro_heavy_blur_no_longer_passes() -> None:
    """RVI-001 exact case: 4-px diagonal stripes, 96 px, re-blur score per Gaussian sigma.

    Before (9-tap box): 0.13 pass, 0.70 fail at sigma 0.4, then falling; PASS from sigma
    ~1.2 and 0.106 at sigma 6 (below the sharp image) while the Laplacian variance fell from
    ~2.7e5 to ~6.
    """
    checker = (np.indices((96, 96)).sum(axis=0) // 4 % 2).astype(np.uint8) * 255
    sharp = assess_blur(checker)
    assert sharp.verdict is Verdict.PASS
    assert sharp.score.value is not None
    assert sharp.score.value < 0.1
    lap0 = laplacian_variance(checker)
    for sigma in (1.2, 2.0, 3.0, 4.0, 6.0):
        img = cv2.GaussianBlur(checker, (0, 0), sigma)
        rep = assess_blur(img)
        assert rep.verdict is Verdict.FAIL, (sigma, rep.score.value)
        assert rep.score.value is not None
        assert rep.score.value > sharp.score.value + 0.4
    assert laplacian_variance(cv2.GaussianBlur(checker, (0, 0), 6.0)) < 1e-3 * lap0


@pytest.mark.parametrize("name", ["noise", "one_over_f", "text", "blocks4"])
def test_score_does_not_fall_back_under_heavy_blur(name: str) -> None:
    """Score at sigma 4..8 never drops below the score at sigma 1.5 (the old curve fell)."""
    sharp = TEXTURES[name]()
    ref = assess_blur(_blur(sharp, 1.5)).score.value
    assert ref is not None
    for s in (4.0, 5.0, 6.0, 7.0, 8.0):
        v = assess_blur(_blur(sharp, s)).score.value
        assert v is not None
        assert v >= ref - 0.05, (s, v, ref)


def _sinusoid_score(period: float, sigma: float = DEFAULT_REBLUR_SIGMA) -> float:
    """Analytic score of a pure sinusoid: a symmetric re-blur scales it by
    H = sum_t w_t cos(2 pi t / P) in phase, so the kept fraction is exactly H; the score is
    (H - w0) / (1 - w0), clipped to [0, 1]. Its limit for a tiny re-blur is cos(2 pi / P)."""
    r = max(1, int(np.ceil(3 * sigma)))
    t = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    w /= w.sum()
    h = float((w * np.cos(2 * np.pi * t / period)).sum())
    return min(1.0, max(0.0, (h - w[r]) / (1 - w[r])))


@pytest.mark.parametrize("period", [4, 5, 6, 8, 12, 16])
def test_pure_sinusoid_score_is_analytic(period: int) -> None:
    """Band-limited content is judged by its period only (limitations L1)."""
    x = np.arange(SIZE, dtype=np.float64)
    row = 128 + 100 * np.cos(2 * np.pi * x / period)
    img = np.tile(np.round(row).astype(np.uint8), (SIZE, 1))
    dirs = reblur_directions(img)
    assert dirs[90] is None  # constant along y
    assert dirs[0] == pytest.approx(_sinusoid_score(period), abs=0.03)
    # diagonal taps see the same period in taps with sigma / sqrt 2
    assert dirs[45] == pytest.approx(
        _sinusoid_score(period, DEFAULT_REBLUR_SIGMA / 2**0.5), abs=0.03
    )
    v = reblur_score(img)
    assert v is not None
    assert v <= np.cos(2 * np.pi / period) + 0.03  # no re-blur scale can exceed this bound


def test_three_px_checkerboard_is_the_documented_limit() -> None:
    """3-px blocks blurred by sigma ~1-1.75 leave a near-pure 6-px-period pattern; its score
    is bounded by cos(2 pi / 6) = 0.5, so it reads as fine detail (PASS) although a milder
    blur (sigma 0.75, harmonics half gone) fails. Heavier blur fails or goes flat."""
    sharp = _checkerboard(3)
    assert assess_blur(sharp).verdict is Verdict.PASS
    for s in (1.0, 1.25, 1.5, 1.75):
        v = assess_blur(_blur(sharp, s)).score.value
        assert v is not None
        assert v <= 0.5, (s, v)
    for s in (2.25, 3.0, 4.0, 6.0, 8.0):
        assert assess_blur(_blur(sharp, s)).verdict is not Verdict.PASS, s
