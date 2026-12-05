"""Chart calibration and colour measurement.

Oracle: a chart of known Lab rendered into a scene, seen through a known homography, then
spoiled with a known linear-RGB colour transform (white balance + cross-talk), uneven light
and noise. Calibration must bring the patches back to their known Lab values.
"""

from __future__ import annotations

import numpy as np
import pytest

from aiimagekit.color import (
    CalibrationThresholds,
    ColorChart,
    CorrectionModel,
    bgr_u8_to_lab,
    calibrate,
    calibrate_from_image,
    check_white_reference,
    delta_e_2000,
    fit_correction,
    lab_to_bgr_u8,
    measure_region,
    sample_chart,
)
from aiimagekit.core import InvalidParameterError, Verdict
from aiimagekit.geometry import apply_homography, detect_markers, estimate_plane_pose

from .synth import distort_colours, marker_layout, reference_chart, render_plane, view_plane

CROSS_TALK = np.array([[1.10, 0.06, 0.00], [0.04, 0.92, 0.05], [0.00, 0.10, 0.78]])
GAINS_ONLY = np.diag([1.2, 0.9, 0.75])


def _scene(matrix: np.ndarray, falloff: float = 0.0, noise: float = 0.0):  # type: ignore[no-untyped-def]
    chart = reference_chart()
    v = view_plane(render_plane(chart))
    return chart, v, distort_colours(v.frame, matrix, falloff, noise)


def test_sampling_an_undistorted_chart_reads_the_reference() -> None:
    chart, v, _ = _scene(np.eye(3))
    s = sample_chart(v.frame, chart, v.plane_to_frame)
    assert s.usable.all()
    de = delta_e_2000(bgr_u8_to_lab(s.observed_bgr), chart.reference_lab)
    assert de.max() < 0.6  # uint8 quantisation of the rendered patches only


def test_diagonal_model_undoes_a_pure_white_balance_error() -> None:
    chart, v, img = _scene(GAINS_ONLY)
    rep = calibrate(sample_chart(img, chart, v.plane_to_frame), chart, "diagonal")
    d = rep.to_dict()["delta_e2000"]
    assert d["before"]["mean"] > 5.0
    assert d["after"]["mean"] < 0.6
    assert rep.verdict is Verdict.PASS
    assert rep.correction is not None
    np.testing.assert_allclose(
        np.diag(rep.correction.coefficients), 1 / np.diag(GAINS_ONLY), rtol=0.02
    )


def test_matrix_model_undoes_cross_talk_that_gains_cannot() -> None:
    chart, v, img = _scene(CROSS_TALK)
    s = sample_chart(img, chart, v.plane_to_frame)
    diag = calibrate(s, chart, CorrectionModel.DIAGONAL)
    full = calibrate(s, chart, CorrectionModel.MATRIX)
    assert full.correction is not None
    assert full.mean_after.value is not None
    assert diag.mean_after.value is not None
    assert full.mean_after.value < 0.6
    assert diag.mean_after.value > 2 * full.mean_after.value
    np.testing.assert_allclose(full.correction.coefficients.T @ CROSS_TALK, np.eye(3), atol=0.02)


def test_uneven_light_and_noise_still_meet_the_requirement() -> None:
    chart, v, img = _scene(CROSS_TALK, falloff=0.25, noise=1.5)
    rep = calibrate(sample_chart(img, chart, v.plane_to_frame), chart, "matrix")
    d = rep.to_dict()["delta_e2000"]
    assert d["before"]["mean"] > 4.0
    assert d["after"]["mean"] <= 3.0
    assert d["after"]["max"] <= 6.0
    assert rep.verdict is Verdict.PASS
    loo = d["leave_one_out"]
    assert loo is not None
    assert loo["mean"] >= d["after"]["mean"] - 1e-9  # unseen colours are never easier


def test_end_to_end_chart_found_through_markers() -> None:
    chart, _v, img = _scene(CROSS_TALK, falloff=0.1, noise=1.0)
    pose = estimate_plane_pose(detect_markers(img), marker_layout())
    assert pose is not None
    rep = calibrate_from_image(img, chart, pose.plane_to_image, "affine")
    assert rep.verdict is Verdict.PASS, rep.to_dict()["delta_e2000"]


def test_corrected_image_matches_the_reference_on_patches() -> None:
    chart, v, img = _scene(CROSS_TALK)
    rep = calibrate(sample_chart(img, chart, v.plane_to_frame), chart, "matrix")
    assert rep.correction is not None
    fixed = rep.correction.apply_bgr_u8(img)
    p = chart.patches[8]
    c = apply_homography(v.plane_to_frame, [p.center])[0]
    region = (round(c[0]) - 5, round(c[1]) - 5, 10, 10)
    measured = measure_region(fixed, region)
    assert float(delta_e_2000(measured.mean_lab, p.lab)) < 1.0
    direct = measure_region(img, region, correction=rep.correction)
    assert direct.corrected
    assert float(delta_e_2000(direct.mean_lab, p.lab)) < 1.0


def test_too_few_patches_is_not_measured() -> None:
    chart = ColorChart.grid("tiny", [(50, 0, 0), (70, 10, 10), (30, -10, 5)], 3, 10, 2)
    obs = lab_to_bgr_u8(chart.reference_lab).astype(float)
    from aiimagekit.color import ChartSample

    s = ChartSample(obs, np.full(3, 100), np.zeros(3, bool))
    rep = calibrate(s, chart, "matrix")
    assert rep.verdict is Verdict.NOT_MEASURED
    assert rep.correction is None
    assert any("usable" in n for n in rep.notes)


def test_clipped_patches_are_excluded_with_a_note() -> None:
    chart, v, _ = _scene(np.eye(3))
    bright = distort_colours(v.frame, np.eye(3) * 1.6)
    s = sample_chart(bright, chart, v.plane_to_frame)
    assert s.clipped[0]  # the white patch blows out
    rep = calibrate(s, chart, "matrix")
    assert not rep.used[0]
    assert any("clipped" in n for n in rep.notes)


def test_patches_outside_the_image_are_reported() -> None:
    chart, v, img = _scene(np.eye(3))
    shift = np.array([[1, 0, 400.0], [0, 1, 0], [0, 0, 1]])  # move the chart off to the right
    s = sample_chart(img, chart, shift @ v.plane_to_frame)
    assert not s.usable.all()


def test_threshold_parameters() -> None:
    chart, v, img = _scene(CROSS_TALK, falloff=0.25, noise=1.5)
    s = sample_chart(img, chart, v.plane_to_frame)
    strict = calibrate(s, chart, "matrix", CalibrationThresholds(max_mean_delta_e=0.05))
    assert strict.verdict is Verdict.FAIL
    with pytest.raises(InvalidParameterError):
        fit_correction(s.observed_bgr[:2], chart.reference_lab[:2], "matrix")


# ---------- region measurement and white reference ----------


def test_region_mean_of_a_uniform_patch_is_its_lab() -> None:
    lab = (62.0, 18.0, -24.0)
    img = np.empty((60, 60, 3), np.uint8)
    img[:] = lab_to_bgr_u8(lab)
    r = measure_region(img, (10, 10, 40, 40))
    assert r.n_pixels == 1600
    assert float(delta_e_2000(r.mean_lab, lab)) < 0.3
    assert r.lab_std.max() < 1e-9
    assert r.hex.startswith("#")


def test_region_mean_is_taken_in_linear_light() -> None:
    """Half black, half white: the linear mean is 0.5 linear (L* ~ 76), not sRGB 128 (L* ~ 54)."""
    img = np.zeros((20, 20, 3), np.uint8)
    img[:, 10:] = 255
    r = measure_region(img, np.ones((20, 20), bool))
    assert r.mean_lab[0] == pytest.approx(116 * 0.5 ** (1 / 3) - 16, abs=0.01)


def test_white_reference_detects_cast_and_uneven_light() -> None:
    paper = np.full((80, 120, 3), 235, np.uint8)
    ok = check_white_reference(paper, (0, 0, 120, 80))
    assert ok.verdict is Verdict.PASS
    assert ok.chroma.value is not None
    assert ok.chroma.value < 0.5

    cast = distort_colours(paper, np.diag([1.0, 1.0, 0.85]))  # R,G,B: weak blue -> yellow cast
    rep = check_white_reference(cast, (0, 0, 120, 80))
    expected = bgr_u8_to_lab(cast[0, 0])
    assert rep.chroma.value == pytest.approx(float(np.hypot(expected[1], expected[2])), abs=1e-6)
    assert rep.chroma.verdict is Verdict.FAIL

    ramp = paper.astype(float) * np.linspace(0.7, 1.0, 120)[None, :, None]
    uneven = check_white_reference(np.round(ramp).astype(np.uint8), (0, 0, 120, 80))
    assert uneven.uniformity.verdict is Verdict.FAIL
