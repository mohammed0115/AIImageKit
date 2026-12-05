"""analyze() + chart-free white balance (OD-B): optional section, relative accuracy."""

from __future__ import annotations

import json

import numpy as np

import aiimagekit as aik
from aiimagekit.color import IlluminantMethod
from aiimagekit.core import Verdict

from .color_scenes import (
    XYZ_A,
    bradford_rgb,
    d65_xyz,
    dominant_colour_scene,
    single_colour_scene,
    symmetric_scene,
    to_image,
)
from .synth import distort_colours, marker_layout, reference_chart, render_plane, view_plane

WARM = np.array([1.0, 0.75, 0.45])
CARD = (10, 10, 30, 30)


def _scene() -> np.ndarray:
    refl = symmetric_scene()
    x, y, w, h = CARD
    refl[y : y + h, x : x + w] = 0.45
    out: np.ndarray = to_image(refl * WARM)
    return out


def _codes(ctx: aik.VisualContext) -> set[str]:
    return {f.code for f in ctx.findings}


def test_default_path_needs_no_chart_and_no_white_balance() -> None:
    d = aik.analyze(_scene(), aik.AnalysisConfig(regions={"card": CARD})).to_dict()
    assert d["color"]["calibration"] is None
    assert d["color"]["white_balance"] is None
    assert d["color"]["accuracy"] == "uncorrected"
    assert d["color"]["regions"]["card"]["white_balanced"] is False
    assert aik.validate_context(d) == []


def test_reference_surface_section() -> None:
    cfg = aik.AnalysisConfig(white_balance=aik.WhiteBalanceSettings(reference_region=CARD))
    ctx = aik.analyze(_scene(), cfg)
    d = json.loads(ctx.to_json())
    wb = d["color"]["white_balance"]
    assert wb["source"] == "reference_surface"
    assert wb["applied"] is True
    assert wb["verdict"] == "pass"
    assert "relative" in wb["accuracy"]
    assert wb["cast_before"]["C"] > 15
    assert wb["cast_after"]["C"] < 0.5
    assert set(wb["method_estimates"]) == {m.value for m in IlluminantMethod}
    assert wb["method_spread_deg"] < 0.5
    assert d["color"]["verdict"] == "pass"
    assert "color.cast_estimated" in _codes(ctx)
    assert aik.validate_context(d) == []


def test_regions_measured_after_white_balance_on_request() -> None:
    plain = aik.AnalysisConfig(
        regions={"card": CARD}, white_balance=aik.WhiteBalanceSettings(reference_region=CARD)
    )
    applied = aik.AnalysisConfig(
        regions={"card": CARD},
        white_balance=aik.WhiteBalanceSettings(reference_region=CARD, apply_to_regions=True),
    )
    before = aik.analyze(_scene(), plain).to_dict()["color"]
    after = aik.analyze(_scene(), applied).to_dict()["color"]
    lab_before = before["regions"]["card"]["mean_lab"]
    lab_after = after["regions"]["card"]["mean_lab"]
    assert np.hypot(lab_before[1], lab_before[2]) > 15
    assert np.hypot(lab_after[1], lab_after[2]) < 0.1
    assert after["accuracy"] == "relative"
    assert after["regions"]["card"]["white_balanced"] is True
    assert after["regions"]["card"]["chart_corrected"] is False


def test_estimate_on_unfit_scene_is_not_measured_not_failed() -> None:
    img = to_image(single_colour_scene(size=128))
    cfg = aik.AnalysisConfig(
        white_balance=aik.WhiteBalanceSettings(method=IlluminantMethod.GREY_WORLD)
    )
    ctx = aik.analyze(img, cfg)
    d = ctx.to_dict()
    assert d["color"]["white_balance"]["applied"] is False
    assert d["color"]["verdict"] == Verdict.NOT_MEASURED.value
    assert "color.white_balance_unreliable" in _codes(ctx)
    assert "color.cast_estimated" not in _codes(ctx)
    assert aik.validate_context(d) == []


def test_chart_wins_over_white_balance_for_regions() -> None:
    v = view_plane(render_plane(reference_chart()))
    img = distort_colours(v.frame, np.diag([1.1, 0.95, 0.8]), 0.0, 0.0)
    cfg = aik.AnalysisConfig(
        marker_layout=marker_layout(),
        chart=reference_chart(),
        regions={"r": (300, 200, 40, 40)},
        white_balance=aik.WhiteBalanceSettings(apply_to_regions=True),
    )
    d = aik.analyze(img, cfg).to_dict()
    assert d["color"]["accuracy"] == "chart"
    assert d["color"]["regions"]["r"]["chart_corrected"] is True
    assert d["color"]["regions"]["r"]["white_balanced"] is False
    assert d["color"]["white_balance"] is not None


def test_validator_checks_the_white_balance_section() -> None:
    cfg = aik.AnalysisConfig(white_balance=aik.WhiteBalanceSettings(reference_region=CARD))
    d = aik.analyze(_scene(), cfg).to_dict()
    del d["color"]["white_balance"]["accuracy"]
    assert "missing color.white_balance.accuracy" in aik.validate_context(d)
    d["color"]["white_balance"] = None
    assert aik.validate_context(d) == []


def test_method_disagreement_makes_the_estimate_not_measured() -> None:
    # Mostly green surfaces + one white patch: grey-world is ~25 deg off, white-patch right.
    img = to_image(dominant_colour_scene() * np.array([0.6, 0.85, 1.0]))
    ws = aik.WhiteBalanceSettings(method=IlluminantMethod.GREY_WORLD)
    ctx = aik.analyze(img, aik.AnalysisConfig(white_balance=ws))
    d = ctx.to_dict()["color"]
    assert d["white_balance"]["method_spread_deg"] > 10
    assert any("disagree" in f.message for f in ctx.findings)
    # Here the wrong grey-world gains also push the white patch into clipping, so the
    # re-estimate after correction is off too: the white balance itself fails. It is advisory
    # (WARNING findings, D-036), so the colour section is not_measured, not fail.
    resid = {m["name"]: m for m in d["white_balance"]["measurements"]}
    assert resid["white_balance.residual_angle_deg"]["verdict"] == "fail"
    assert d["white_balance"]["verdict"] == "fail"
    assert d["warnings"] == ["white_balance"]
    assert d["verdict"] == "not_measured"
    assert ctx.verdict is Verdict.NOT_MEASURED
    # The same scene with every method agreeing is not flagged.
    ok = aik.analyze(to_image(symmetric_scene() * WARM), aik.AnalysisConfig(white_balance=ws))
    assert ok.to_dict()["color"]["verdict"] == "pass"


def test_disagreement_alone_gives_not_measured() -> None:
    # Bradford D65 -> A light: grey-world stays right (0.1 deg) but grey-edge is ~7 deg off.
    # Nothing in the image says which is right, so the estimate is reported, not trusted.
    m = bradford_rgb(d65_xyz(), XYZ_A)
    m = m * (0.5 / (m @ np.ones(3)).max())
    img = to_image(np.clip(symmetric_scene(5) @ m.T, 0.002, 1.0))
    ws = aik.WhiteBalanceSettings(method=IlluminantMethod.GREY_WORLD)
    ctx = aik.analyze(img, aik.AnalysisConfig(white_balance=ws))
    d = ctx.to_dict()["color"]
    assert d["white_balance"]["applied"] is True
    assert d["white_balance"]["verdict"] == "pass"
    assert d["white_balance"]["method_spread_deg"] > 5
    assert d["verdict"] == "not_measured"
