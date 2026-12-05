"""Quality checks. Oracles: analytic values and images built with a known degradation."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from aiimagekit.core import InvalidImageError, InvalidParameterError, Verdict
from aiimagekit.quality import (
    ExposureStatus,
    ExposureThresholds,
    GlareThresholds,
    QualityThresholds,
    assess_blur,
    assess_exposure,
    assess_glare,
    assess_quality,
    immerkaer_sigma,
    reblur_directions,
    reblur_score,
)

from .synth import add_noise, detailed_bgr, detailed_texture, disc_mask, smooth_ramp

# ---------- blur ----------


def test_reblur_of_ideal_patterns_is_analytic() -> None:
    """Oracles that need no tuning.

    * An isolated ideal step keeps exactly the centre tap w0 of its difference: score 0.
      Along the step there is no structure: that direction is skipped (None).
    * 1-px stripes alternate at Nyquist, where a Gaussian keeps less than w0: clipped to 0.
    * A linear ramp is invariant under a symmetric re-blur: score ~1 (border taps only).
    """
    step = np.full((64, 64), 50, np.uint8)
    step[:, 32:] = 200
    dirs = reblur_directions(step)
    assert dirs[0] == pytest.approx(0.0, abs=0.01)
    assert dirs[90] is None
    stripes = np.zeros((64, 64), np.uint8)
    stripes[:, ::2] = 200
    stripes[:, 1::2] = 50
    assert reblur_score(stripes) == 0.0
    ramp = np.tile((np.arange(48) * 5).astype(np.uint8), (48, 1))
    ramp_dirs = reblur_directions(ramp)
    assert ramp_dirs[90] is None
    assert all(v is not None and v > 0.9 for a, v in ramp_dirs.items() if a != 90), ramp_dirs


def test_structure_in_one_direction_only_is_not_called_blurred() -> None:
    stripes = np.zeros((64, 64), np.uint8)
    stripes[:, ::2] = 255
    assert reblur_score(stripes) < 0.2  # vertical direction has no structure: skipped
    assert reblur_directions(stripes)[90] is None


def test_flat_image_is_not_measured() -> None:
    """Flat = no structure: neither sharp nor blurred (score None, verdict NOT_MEASURED)."""
    flat = np.full((64, 64), 128, np.uint8)
    assert reblur_score(flat) is None
    rep = assess_blur(flat)
    assert rep.verdict is Verdict.NOT_MEASURED
    assert rep.worst_direction_deg is None
    dither = (128 + np.random.default_rng(0).integers(0, 2, (64, 64))).astype(np.uint8)
    assert assess_blur(dither).verdict is Verdict.NOT_MEASURED  # 1-level noise only


def test_structure_without_detail_reads_as_blurred() -> None:
    """A ramp of 2 grey levels per pixel has structure but no step above quantisation."""
    ramp = np.tile((np.arange(100) * 2).astype(np.uint8), (100, 1))
    assert reblur_score(ramp) == 1.0
    assert assess_blur(ramp).verdict is Verdict.FAIL


def test_reblur_rises_strictly_with_gaussian_sigma() -> None:
    sharp = detailed_texture(1)
    values = [
        reblur_score(cv2.GaussianBlur(sharp, (0, 0), s)) if s else reblur_score(sharp)
        for s in (0, 0.7, 1.5, 3.0, 5.0)
    ]
    assert all(a < b for a, b in itertools.pairwise(values)), values


@pytest.mark.parametrize("angle", [0, 30, 45, 90, 135])
def test_motion_blur_is_caught_in_any_direction(angle: int) -> None:
    sharp = detailed_texture(2)
    k = np.zeros((41, 41), np.float32)
    dx, dy = 15 * np.cos(np.radians(angle)), 15 * np.sin(np.radians(angle))
    cv2.line(k, (round(20 - dx), round(20 - dy)), (round(20 + dx), round(20 + dy)), 1.0, 1)
    blurred = cv2.filter2D(sharp, -1, k / k.sum())
    report, base = assess_quality(blurred), assess_quality(sharp)
    assert base.blur.verdict is Verdict.PASS
    assert report.blur.score.value is not None
    assert base.blur.score.value is not None
    assert report.blur.score.value > base.blur.score.value + 0.25
    assert report.blur.anisotropy > 0.15
    assert report.blur.worst_direction_deg is not None
    gap = abs(report.blur.worst_direction_deg - angle) % 180
    assert min(gap, 180 - gap) <= 22.5 + 1e-9
    assert report.blur.motion_likely  # detail left along the motion (D-048)
    assert report.blur.to_dict()["motion_likely"] is True


@pytest.mark.parametrize("angle", [0, 45, 90, 135])
def test_worst_direction_is_the_motion_direction(angle: int) -> None:
    """Oracle: the motion direction is known by construction (x right, y down)."""
    sharp = detailed_texture(8)
    k = np.zeros((31, 31), np.float32)
    dx, dy = 10 * np.cos(np.radians(angle)), 10 * np.sin(np.radians(angle))
    cv2.line(k, (round(15 - dx), round(15 - dy)), (round(15 + dx), round(15 + dy)), 1.0, 1)
    rep = assess_quality(cv2.filter2D(sharp, -1, k / k.sum()))
    assert rep.blur.worst_direction_deg == angle


def test_defocus_is_isotropic() -> None:
    rep = assess_quality(cv2.GaussianBlur(detailed_bgr(9), (0, 0), 2.5))
    assert rep.blur.verdict is Verdict.FAIL
    assert rep.blur.anisotropy < 0.08
    assert not rep.blur.motion_likely


def _directional_texture(seed: int, angle: float = 0.0) -> np.ndarray:
    """Fine lines along ``angle`` degrees: long correlation along, short across."""
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(0, 1, (1024, 1024)), (0, 0), sigmaX=12, sigmaY=0.7)
    g = ((g - g.min()) / (g.max() - g.min()) * 170 + 40).astype(np.uint8)
    if angle:
        g = cv2.warpAffine(g, cv2.getRotationMatrix2D((512, 512), angle, 1.0), (1024, 1024))
    return np.ascontiguousarray(g[256:768, 256:768])


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0])
@pytest.mark.parametrize("sigma", [1.0, 1.5])
def test_blurred_directional_texture_is_not_called_motion(angle: float, sigma: float) -> None:
    """Downstream report (D-048): a directional texture was reported as motion blur.

    Slight defocus of a line texture is anisotropic, but there is no detail at all along the
    lines (fine score ~1), unlike linear motion over isotropic detail."""
    rep = assess_blur(cv2.GaussianBlur(_directional_texture(1, angle), (0, 0), sigma))
    assert rep.verdict is Verdict.FAIL
    assert rep.anisotropy > 0.15  # the old rule would have called this motion
    assert not rep.motion_likely


def test_motion_finding_follows_motion_likely() -> None:
    import aiimagekit as aik

    texture = cv2.GaussianBlur(_directional_texture(1), (0, 0), 1.0)
    codes = {f.code for f in aik.analyze(texture).findings}
    assert "quality.blur" in codes
    assert "quality.motion_blur" not in codes
    k = np.zeros((9, 9), np.float32)
    k[4, :] = 1 / 9
    moved = cv2.filter2D(detailed_texture(1), -1, k)
    assert "quality.motion_blur" in {f.code for f in aik.analyze(moved).findings}


def test_blur_verdict_threshold_is_a_parameter() -> None:
    img = cv2.GaussianBlur(detailed_bgr(3), (0, 0), 1.5)
    score = assess_quality(img).blur.score.value
    assert score is not None
    assert (
        assess_quality(img, QualityThresholds(max_blur_score=score + 0.01)).blur.verdict
        is Verdict.PASS
    )
    assert (
        assess_quality(img, QualityThresholds(max_blur_score=score - 0.01)).blur.verdict
        is Verdict.FAIL
    )


def test_bad_blur_parameters() -> None:
    with pytest.raises(InvalidParameterError):
        reblur_score(np.zeros((16, 16), np.uint8), sigma=0.2)
    for bad in (0.0, 1.01, -1.0, float("nan")):
        with pytest.raises(InvalidParameterError):
            assess_blur(np.zeros((16, 16), np.uint8), max_score=bad)


@pytest.mark.parametrize(
    "kw",
    [
        {"max_blur_score": 0.0},
        {"max_blur_score": -1.0},
        {"max_blur_score": 1.01},
        {"max_blur_score": float("nan")},
        {"max_noise_sigma": -5.0},
        {"max_noise_sigma": 0.0},
        {"max_noise_sigma": float("inf")},
        {"max_noise_sigma": float("nan")},
        {"blur_reblur_sigma": 0.2},
        {"blur_reblur_sigma": 6.0},
    ],
)
def test_quality_thresholds_validate_at_construction(kw: dict[str, float]) -> None:
    with pytest.raises(InvalidParameterError):
        QualityThresholds(**kw)  # type: ignore[arg-type]


def test_max_blur_score_one_turns_the_blur_verdict_off() -> None:
    heavy = cv2.GaussianBlur(detailed_bgr(3), (0, 0), 6.0)
    assert assess_quality(heavy).blur.verdict is Verdict.FAIL
    off = assess_quality(heavy, QualityThresholds(max_blur_score=1.0))
    assert off.blur.score.value == pytest.approx(1.0, abs=0.05)
    assert off.blur.verdict is Verdict.PASS
    flat = np.full((64, 64, 3), 128, np.uint8)
    assert (
        assess_quality(flat, QualityThresholds(max_blur_score=1.0)).blur.verdict
        is Verdict.NOT_MEASURED
    )


# ---------- exposure ----------


def test_exposure_fractions_are_exact() -> None:
    img = np.full((100, 100, 3), 120, np.uint8)
    img[:10, :] = 255  # 10 % clipped highlights
    img[10:13, :] = 0  # 3 % crushed shadows
    r = assess_exposure(img)
    assert r.highlights.value == pytest.approx(0.10)
    assert r.shadows.value == pytest.approx(0.03)
    assert r.status is ExposureStatus.OVER
    expected_mean = (10 * 255 + 3 * 0 + 87 * 120) / 100
    assert r.mean_luma == pytest.approx(expected_mean, abs=1e-9)


def test_one_clipped_channel_counts_as_clipped() -> None:
    img = np.full((50, 50, 3), 100, np.uint8)
    img[:5, :, 2] = 255  # red channel blown on 10 % of the rows
    assert assess_exposure(img).highlights.value == pytest.approx(0.10)


@pytest.mark.parametrize(
    ("gain", "status"),
    [(0.15, ExposureStatus.UNDER), (1.0, ExposureStatus.OK), (2.4, ExposureStatus.OVER)],
)
def test_exposure_status_follows_a_known_gain(gain: float, status: ExposureStatus) -> None:
    base = detailed_bgr(4).astype(np.float32)  # values 40..210, mean ~125
    img = np.clip(np.round(base * gain), 0, 255).astype(np.uint8)
    r = assess_exposure(img)
    assert r.status is status
    assert r.mean_luma == pytest.approx(float(img[..., 0].mean()), abs=0.51)


def test_high_contrast_scene_is_both() -> None:
    img = np.full((100, 100, 3), 128, np.uint8)
    img[:20] = 0
    img[20:40] = 255
    assert assess_exposure(img).status is ExposureStatus.BOTH


def test_exposure_thresholds_validate() -> None:
    with pytest.raises(InvalidParameterError):
        ExposureThresholds(min_mean_luma=200, max_mean_luma=100)


# ---------- glare ----------


def test_glare_area_matches_the_painted_discs() -> None:
    img = detailed_bgr(5, 400)
    truth = np.zeros(img.shape[:2], bool)
    for cx, cy, r in ((80, 90, 12), (300, 250, 20), (200, 340, 6)):
        m = disc_mask(img.shape[:2], cx, cy, r)
        img[m] = (252, 253, 255)
        truth |= m
    rep = assess_glare(img)
    assert rep.n_regions == 3
    assert rep.fraction.value == pytest.approx(truth.mean(), abs=1e-12)
    assert rep.regions[0].area_px == int(disc_mask(img.shape[:2], 300, 250, 20).sum())
    assert rep.verdict is Verdict.FAIL  # ~1.2 % > 1 %


def test_bright_saturated_colour_is_not_glare() -> None:
    img = np.full((100, 100, 3), 90, np.uint8)
    img[20:60, 20:60] = (0, 255, 255)  # BGR yellow: bright but fully saturated
    rep = assess_glare(img)
    assert rep.fraction.value == 0.0
    assert rep.verdict is Verdict.PASS


def test_isolated_hot_pixels_are_ignored() -> None:
    img = np.full((100, 100, 3), 90, np.uint8)
    img[10, 10] = img[50, 70] = 255
    assert assess_glare(img).n_regions == 0
    assert assess_glare(img, GlareThresholds(min_blob_px=1)).n_regions == 2


def _light_matte_texture(seed: int = 0) -> np.ndarray:
    """256 x 256 grey squares (16 px) of values 200..248: light, matte, nothing clipped."""
    rng = np.random.default_rng(seed)
    cells = rng.integers(200, 249, size=(16, 16)).astype(np.uint8)
    grey = np.kron(cells, np.ones((16, 16), np.uint8))
    return np.repeat(grey[:, :, None], 3, axis=2)


def test_light_matte_subject_is_not_glare() -> None:
    """Downstream report (D-039): a light-grey matte texture failed glare at defaults."""
    img = _light_matte_texture()
    assert img.max() == 248
    rep = assess_glare(img)
    assert rep.fraction.value == 0.0
    assert rep.verdict is Verdict.PASS
    assert assess_quality(img).glare.verdict is Verdict.PASS
    # The pre-D-039 rule (no clipped core needed) counts every bright colourless pixel.
    legacy = assess_glare(img, GlareThresholds(min_core_value=None))
    assert legacy.fraction.value == pytest.approx(np.mean(img[..., 0] >= 240), abs=1e-12)
    assert 0.10 < legacy.fraction.value < 0.30
    assert legacy.verdict is Verdict.FAIL
    # The documented workaround works for both rules.
    for core in (None, 250):
        th = GlareThresholds(min_value=249, min_core_value=core)
        assert assess_glare(img, th).fraction.value == 0.0


def test_highlight_on_a_light_subject_is_still_glare() -> None:
    img = _light_matte_texture()
    m = disc_mask(img.shape[:2], 128, 128, 20)
    img[m] = 254  # a clipped specular spot on the light subject
    rep = assess_glare(img)
    assert rep.n_regions >= 1
    assert rep.fraction.value is not None
    assert rep.fraction.value >= m.mean()  # the spot plus bright subject pixels it touches
    assert rep.verdict is Verdict.FAIL


def test_core_level_never_below_min_value() -> None:
    img = np.full((64, 64, 3), 90, np.uint8)
    img[10:30, 10:30] = 252
    # min_value above the core level: the core level becomes min_value.
    assert assess_glare(img, GlareThresholds(min_value=253)).n_regions == 0
    assert assess_glare(img, GlareThresholds(min_value=252)).n_regions == 1
    with pytest.raises(InvalidParameterError):
        GlareThresholds(min_core_value=0)
    with pytest.raises(InvalidParameterError):
        GlareThresholds(min_core_value=256)


def test_glare_region_limits_the_check_and_the_denominator() -> None:
    img = np.full((100, 200, 3), 90, np.uint8)
    img[20:40, 20:40] = 255  # 400 px of glare in the left half
    whole = assess_glare(img)
    assert whole.fraction.value == pytest.approx(400 / 20_000)
    assert whole.checked_px == 20_000
    assert not whole.region
    left = assess_glare(img, region=(0, 0, 100, 100))
    assert left.fraction.value == pytest.approx(400 / 10_000)
    assert left.checked_px == 10_000
    assert left.region
    right = np.zeros(img.shape[:2], bool)
    right[:, 100:] = True
    rep = assess_glare(img, region=right)
    assert rep.fraction.value == 0.0
    assert rep.verdict is Verdict.PASS
    assert rep.to_dict()["region"] is True
    empty = assess_glare(img, region=np.zeros(img.shape[:2], bool))
    assert empty.verdict is Verdict.NOT_MEASURED
    assert empty.checked_px == 0
    with pytest.raises(InvalidParameterError):
        assess_glare(img, region=np.zeros((5, 5), bool))


def test_glare_region_is_scaled_with_the_analysis_image() -> None:
    img = np.full((800, 1600, 3), 90, np.uint8)
    img[100:200, 100:200] = 255  # glare in the left half only
    th = QualityThresholds(analysis_side=400)  # scale 0.25
    whole = assess_quality(img, th)
    assert whole.glare.fraction.value == pytest.approx(10_000 / (800 * 1600), rel=0.02)
    right = assess_quality(img, th, glare_region=(800, 0, 800, 800))
    assert right.glare.fraction.value == 0.0
    assert right.glare.checked_px == 200 * 200
    mask = np.zeros(img.shape[:2], bool)
    mask[:, :800] = True
    left = assess_quality(img, th, glare_region=mask)
    assert left.glare.fraction.value == pytest.approx(10_000 / (800 * 800), rel=0.02)
    assert left.blur.to_dict() == whole.blur.to_dict()  # other checks see the whole image


# ---------- noise ----------


@pytest.mark.parametrize("sigma", [1.0, 3.0, 6.0, 10.0])
def test_immerkaer_recovers_known_noise_on_a_ramp(sigma: float) -> None:
    noisy = add_noise(smooth_ramp(), sigma, seed=int(sigma))
    assert immerkaer_sigma(noisy) == pytest.approx(sigma, rel=0.08, abs=0.35)


def test_noise_verdict() -> None:
    ramp = np.repeat(add_noise(smooth_ramp(), 12.0)[:, :, None], 3, axis=2)
    assert assess_quality(ramp).noise.verdict is Verdict.FAIL
    clean = np.repeat(add_noise(smooth_ramp(), 1.0)[:, :, None], 3, axis=2)
    assert assess_quality(clean).noise.verdict is Verdict.PASS


def test_noise_is_advisory_in_the_quality_verdict() -> None:
    noisy = np.clip(detailed_bgr(6) + np.random.default_rng(0).normal(0, 12, (512, 512, 3)), 0, 255)
    rep = assess_quality(noisy.astype(np.uint8))
    assert rep.noise.verdict is Verdict.FAIL
    assert rep.failing() == ["noise"]
    assert rep.warnings() == ["noise"]
    assert rep.verdict is Verdict.PASS
    assert rep.to_dict()["warnings"] == ["noise"]


# ---------- whole report ----------


def test_clean_image_passes_everything_and_is_deterministic() -> None:
    img = detailed_bgr(6)
    a, b = assess_quality(img), assess_quality(img)
    assert a.verdict is Verdict.PASS, a.to_dict()
    assert a.to_dict() == b.to_dict()


def test_large_images_are_analysed_downscaled() -> None:
    big = cv2.resize(detailed_bgr(7, 512), (1000, 1000), interpolation=cv2.INTER_NEAREST)
    r = assess_quality(big, QualityThresholds(analysis_side=500))
    assert r.analysis_scale == pytest.approx(0.5)


def test_bad_input_raises_library_errors() -> None:
    with pytest.raises(InvalidImageError):
        assess_quality(np.zeros((10, 10, 3), np.float32))  # type: ignore[arg-type]
    with pytest.raises(InvalidImageError):
        assess_quality(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(InvalidImageError):
        assess_quality(np.zeros((20, 20, 4), np.uint8))


def test_blur_and_noise_accept_bgr_like_the_other_checks() -> None:
    """Downstream report: assess_blur raised on a colour image."""
    from aiimagekit.core import to_gray
    from aiimagekit.quality import assess_noise, laplacian_variance

    img = cv2.GaussianBlur(detailed_bgr(4), (0, 0), 1.0)
    gray = to_gray(img)
    assert assess_blur(img).to_dict() == assess_blur(gray).to_dict()
    assert reblur_directions(img) == reblur_directions(gray)
    assert reblur_score(img) == reblur_score(gray)
    assert laplacian_variance(img) == laplacian_variance(gray)
    assert immerkaer_sigma(img) == immerkaer_sigma(gray)
    assert assess_noise(img).to_dict() == assess_noise(gray).to_dict()
    with pytest.raises(InvalidImageError):
        assess_blur(np.zeros((16, 16, 4), np.uint8))


def _plain_surface_with_markers(amp: float = 200.0) -> np.ndarray:
    """Strong smooth shading (no texture) plus four sharp markers in the corners."""
    from aiimagekit.geometry.markers import render_marker

    h = w = 1024
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    shade = 0.5 + 0.5 * np.sin(xx / w * np.pi * 2) * np.sin(yy / h * np.pi * 1.5)
    g = np.round(30 + amp * shade).astype(np.uint8)
    for i, (cx, cy) in enumerate(((100, 100), (900, 100), (100, 900), (900, 900))):
        g[cy - 40 : cy + 40, cx - 40 : cx + 40] = 255
        g[cy - 30 : cy + 30, cx - 30 : cx + 30] = render_marker(i, 60)
    return g


def test_blur_region_limits_the_score_to_the_region() -> None:
    """Downstream report (D-044): smooth shading lifts the whole-image score; the markers
    alone are sharp."""
    g = _plain_surface_with_markers()
    whole = assess_blur(g).score.value
    assert whole is not None
    assert whole > 0.35
    marker = assess_blur(g, region=(60, 60, 80, 80))
    assert marker.region
    assert marker.score.value is not None
    assert marker.score.value < 0.1
    assert marker.to_dict()["region"] is True
    # The same marker blurred reads as blurred inside the region.
    soft = cv2.GaussianBlur(g, (0, 0), 2.0)
    assert assess_blur(soft, region=(60, 60, 80, 80)).verdict is Verdict.FAIL
    # A shaded plain region: no detail above quantisation scores 1.0 (as for a whole image),
    # or not_measured with the texture guard; an empty region is not measured.
    assert assess_blur(g, region=(400, 400, 60, 60)).score.value == 1.0
    guarded = assess_blur(g, region=(400, 400, 60, 60), min_detail_fraction=0.01)
    assert guarded.verdict is Verdict.NOT_MEASURED
    assert assess_blur(g, region=np.zeros(g.shape, bool)).verdict is Verdict.NOT_MEASURED
    with pytest.raises(InvalidParameterError):
        assess_blur(g, region=np.zeros((5, 5), bool))


def test_blur_region_through_assess_quality_is_scaled() -> None:
    g = cv2.resize(_plain_surface_with_markers(), (2048, 2048), interpolation=cv2.INTER_NEAREST)
    rep = assess_quality(g, QualityThresholds(analysis_side=1024), blur_region=(120, 120, 160, 160))
    assert rep.blur.region
    assert rep.blur.score.value is not None
    assert rep.blur.score.value < 0.1


def test_min_detail_fraction_turns_too_little_texture_into_not_measured() -> None:
    g = _plain_surface_with_markers(amp=60.0)
    heavy = cv2.GaussianBlur(detailed_bgr(1), (0, 0), 8.0)
    assert assess_blur(heavy).verdict is Verdict.FAIL  # default: few steps = blurred
    th = QualityThresholds(blur_min_detail_fraction=0.05)
    assert assess_quality(g, th).blur.verdict is Verdict.NOT_MEASURED
    assert assess_quality(heavy, th).blur.verdict is Verdict.NOT_MEASURED  # documented cost
    assert assess_quality(detailed_bgr(1), th).blur.verdict is Verdict.PASS
    with pytest.raises(InvalidParameterError):
        QualityThresholds(blur_min_detail_fraction=1.0)
