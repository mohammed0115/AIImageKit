"""Facade + VisualContext: end-to-end on scenes with known ground truth."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import aiimagekit as aik
from aiimagekit.context import FINDING_CODES, JSON_SCHEMA, SCHEMA_VERSION
from aiimagekit.core import Verdict

from .synth import (
    detailed_bgr,
    disc_mask,
    distort_colours,
    marker_layout,
    reference_chart,
    render_plane,
    view_plane,
)

ROOT = Path(__file__).resolve().parents[1]


def _codes(ctx: aik.VisualContext) -> set[str]:
    return {f.code for f in ctx.findings}


def test_clean_image_passes_and_is_valid_json() -> None:
    ctx = aik.analyze(detailed_bgr(1))
    d = ctx.to_dict()
    assert ctx.verdict is Verdict.PASS
    assert aik.validate_context(d) == []
    assert d["schema_version"] == SCHEMA_VERSION
    assert json.loads(ctx.to_json())["quality"]["verdict"] == "pass"
    assert d["geometry"]["verdict"] == "not_measured"  # nothing requested
    assert ctx.summary().startswith("Verdict pass")


def test_analysis_is_deterministic() -> None:
    img = distort_colours(view_plane(render_plane(reference_chart())).frame, np.eye(3), 0.1, 1.0)
    cfg = aik.AnalysisConfig(
        marker_layout=marker_layout(), chart=reference_chart(), detect_quad=True
    )
    assert aik.analyze(img, cfg).to_json() == aik.analyze(img.copy(), cfg).to_json()


def test_degradations_become_findings() -> None:
    img = cv2.GaussianBlur(detailed_bgr(2), (0, 0), 3.0)
    img[disc_mask(img.shape[:2], 200, 200, 40)] = 255
    ctx = aik.analyze(img)
    assert ctx.verdict is Verdict.FAIL
    assert {"quality.blur", "quality.glare"} <= _codes(ctx)
    assert "quality.blur" in ctx.summary() or "blurred" in ctx.summary()


# ---------- verdict rule (D-036): only ERROR-level failures make the verdict fail ----------


def _noisy(img: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.clip(img + rng.normal(0.0, sigma, img.shape), 0, 255).astype(np.uint8)


def _severities(ctx: aik.VisualContext) -> dict[str, str]:
    return {f.code: f.severity.value for f in ctx.findings}


def test_noise_only_is_a_warning_not_a_fail() -> None:
    ctx = aik.analyze(_noisy(detailed_bgr(11)))
    q = ctx.to_dict()["quality"]
    assert q["noise"]["verdict"] == "fail"  # the check itself still reports its limit
    assert q["failing"] == ["noise"]
    assert q["warnings"] == ["noise"]
    assert q["verdict"] == "pass"
    assert ctx.verdict is Verdict.PASS
    assert _severities(ctx) == {"quality.noise": "warning"}
    assert ctx.summary().startswith("Verdict pass. warning:")


def test_blur_only_fails() -> None:
    ctx = aik.analyze(cv2.GaussianBlur(detailed_bgr(11), (0, 0), 3.0))
    q = ctx.to_dict()["quality"]
    assert q["failing"] == ["blur"]
    assert q["warnings"] == []
    assert q["verdict"] == "fail"
    assert ctx.verdict is Verdict.FAIL
    assert _severities(ctx) == {"quality.blur": "error"}


def test_blur_and_noise_fail_on_the_blur() -> None:
    # Added noise would read as detail and hide the blur (limitations L1), so the noise limit
    # is lowered instead to make both checks fail on one blurred image.
    cfg = aik.AnalysisConfig(quality=aik.QualityThresholds(max_noise_sigma=0.05))
    ctx = aik.analyze(cv2.GaussianBlur(detailed_bgr(11), (0, 0), 3.0), cfg)
    q = ctx.to_dict()["quality"]
    assert q["failing"] == ["blur", "noise"]
    assert q["warnings"] == ["noise"]
    assert q["verdict"] == "fail"
    assert ctx.verdict is Verdict.FAIL
    assert _severities(ctx) == {"quality.blur": "error", "quality.noise": "warning"}


def test_flat_image_is_not_measured_even_with_a_noise_warning() -> None:
    flat = np.full((300, 400, 3), 128, np.uint8)
    ctx = aik.analyze(flat)
    assert ctx.verdict is Verdict.NOT_MEASURED
    assert ctx.to_dict()["quality"]["warnings"] == []
    assert ctx.findings == ()
    # An advisory failure never upgrades not_measured to pass: one-level dither is still
    # flat for blur, while a very low noise limit makes the noise check fail.
    dither = (128 + (np.indices((300, 400)).sum(axis=0) % 2)).astype(np.uint8)
    cfg = aik.AnalysisConfig(quality=aik.QualityThresholds(max_noise_sigma=0.01))
    ctx = aik.analyze(dither, cfg)
    q = ctx.to_dict()["quality"]
    assert q["blur"]["verdict"] == "not_measured"
    assert q["warnings"] == ["noise"]
    assert q["verdict"] == "not_measured"
    assert ctx.verdict is Verdict.NOT_MEASURED


def test_quality_only_verdict_fails_exactly_when_an_error_finding_is_present() -> None:
    # Without markers or a chart every ERROR finding is a failed quality check.
    blurred = cv2.GaussianBlur(detailed_bgr(11), (0, 0), 3.0)
    for img in (detailed_bgr(11), _noisy(detailed_bgr(11)), blurred, _noisy(blurred, 2.0)):
        ctx = aik.analyze(img)
        has_error = any(f.severity.value == "error" for f in ctx.findings)
        assert (ctx.verdict is Verdict.FAIL) == has_error, ctx.summary()


def test_dark_image_is_underexposed() -> None:
    ctx = aik.analyze((detailed_bgr(3) * 0.15).astype(np.uint8))
    assert "quality.underexposed" in _codes(ctx)


def test_full_scene_markers_chart_regions_white() -> None:
    chart = reference_chart()
    v = view_plane(render_plane(chart))
    img = distort_colours(v.frame, np.diag([1.15, 0.95, 0.8]), falloff=0.1, noise=1.0)
    p = chart.patches[0]  # white patch = white reference
    c = aik.geometry.apply_homography(v.plane_to_frame, [p.center])[0]
    white = (round(c[0]) - 12, round(c[1]) - 12, 24, 24)
    cfg = aik.AnalysisConfig(
        marker_layout=marker_layout(),
        chart=chart,
        regions={"patch_white": white},
        white_reference=white,
    )
    ctx = aik.analyze(img, cfg)
    d = ctx.to_dict()
    assert aik.validate_context(d) == []
    assert d["geometry"]["verdict"] == "pass"
    assert d["geometry"]["plane_pose"]["reprojection_rms_px"] < 0.6
    assert d["color"]["calibration"]["verdict"] == "pass"
    # the camera cast fails the raw white check; the chart-corrected region is near the truth
    assert d["color"]["white_reference"]["verdict"] == "fail"
    # ... but a white-reference failure is a WARNING finding, so it is advisory (D-036)
    assert d["color"]["warnings"] == ["white_reference"]
    assert d["color"]["verdict"] == "pass"
    region = d["color"]["regions"]["patch_white"]
    assert region["chart_corrected"] is True
    assert float(aik.delta_e_2000(region["mean_lab"], p.lab)) < 1.5
    # px per mm at the image centre: camera f=900 px at 330 mm -> ~2.7 (tilted, so roughly)
    assert 2.0 < d["geometry"]["plane_pose"]["px_per_unit_at_image_centre"] < 3.5


def test_chart_without_markers_is_not_measured() -> None:
    chart = reference_chart()
    img = view_plane(render_plane(chart, markers=False)).frame
    ctx = aik.analyze(img, aik.AnalysisConfig(marker_layout=marker_layout(), chart=chart))
    assert {"geometry.no_markers", "color.not_calibrated"} <= _codes(ctx)
    assert ctx.verdict in (Verdict.NOT_MEASURED, Verdict.FAIL)
    assert ctx.to_dict()["color"]["verdict"] == "not_measured"


def test_file_input_records_loading(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.fromarray(detailed_bgr(4, 256)[:, :128, ::-1].copy()).save(
        buf, "PNG", exif=exif.tobytes()
    )
    p = tmp_path / "x.png"
    p.write_bytes(buf.getvalue())
    d = aik.analyze(p).to_dict()
    assert d["image"]["source"]["source_format"] == "PNG"
    assert d["image"]["source"]["orientation_applied"] is True
    assert (d["image"]["width"], d["image"]["height"]) == (256, 128)


def test_refused_input_raises_a_library_error() -> None:
    with pytest.raises(aik.AIImageKitError):
        aik.analyze(b"GIF89a....")


def test_validator_catches_broken_payloads() -> None:
    d = aik.analyze(detailed_bgr(5)).to_dict()
    bad = dict(d, schema_version="2.0.0")
    assert aik.validate_context(bad)
    bad = dict(d, findings=[{"code": "nope", "severity": "error", "message": ""}])
    assert aik.validate_context(bad)
    bad = {k: v for k, v in d.items() if k != "quality"}
    assert aik.validate_context(bad) == ["missing quality"]


def test_published_schema_file_matches_the_code() -> None:
    on_disk = json.loads((ROOT / "docs" / "visual_context.schema.json").read_text("utf-8"))
    assert on_disk == JSON_SCHEMA
    assert sorted(
        on_disk["properties"]["findings"]["items"]["properties"]["code"]["enum"]
    ) == sorted(FINDING_CODES)


def test_glare_region_in_analysis_config() -> None:
    img = detailed_bgr(5)
    img[disc_mask(img.shape[:2], 60, 60, 30)] = 255
    assert "quality.glare" in _codes(aik.analyze(img))
    h, w = img.shape[:2]
    away = aik.AnalysisConfig(glare_region=(w // 2, h // 2, w - w // 2, h - h // 2))
    ctx = aik.analyze(img, away)
    assert "quality.glare" not in _codes(ctx)
    glare = ctx.to_dict()["quality"]["glare"]
    assert glare["region"] is True
    assert glare["checked_px"] > 0
    assert not aik.validate_context(ctx.to_dict())
    inside = aik.AnalysisConfig(glare_region=(0, 0, w // 2, h // 2))
    msgs = [f.message for f in aik.analyze(img, inside).findings if f.code == "quality.glare"]
    assert msgs
    assert "glare region" in msgs[0]


def test_marker_quiet_zones_are_left_out_of_glare() -> None:
    """Downstream report (D-043): white marker margins read as ~6 % glare."""
    img = view_plane(render_plane()).frame
    off = aik.AnalysisConfig(marker_layout=marker_layout(), exclude_known_from_glare=False)
    glare_off = aik.analyze(img, off).to_dict()["quality"]["glare"]
    assert glare_off["verdict"] == "fail"
    assert glare_off["fraction"]["value"] > 0.03
    ctx = aik.analyze(img, aik.AnalysisConfig(marker_layout=marker_layout()))
    glare = ctx.to_dict()["quality"]["glare"]
    assert glare["verdict"] == "pass"
    assert glare["fraction"]["value"] == 0.0
    assert glare["region"] is True
    assert "quality.glare" not in _codes(ctx)


def test_white_reference_and_explicit_exclusion_are_left_out_of_glare() -> None:
    from aiimagekit.quality import GlareThresholds

    img = detailed_bgr(5)
    img[40:140, 40:240] = 242  # a white reference that passes its own check (L* ~ 95)
    legacy = aik.QualityThresholds(glare=GlareThresholds(min_core_value=None))
    ref = (40, 40, 200, 100)
    assert "quality.glare" in _codes(aik.analyze(img, aik.AnalysisConfig(quality=legacy)))
    cfg = aik.AnalysisConfig(quality=legacy, white_reference=ref)
    assert "quality.glare" not in _codes(aik.analyze(img, cfg))
    kept = aik.AnalysisConfig(quality=legacy, white_reference=ref, exclude_known_from_glare=False)
    assert "quality.glare" in _codes(aik.analyze(img, kept))
    explicit = aik.AnalysisConfig(quality=legacy, glare_exclude=ref)
    assert "quality.glare" not in _codes(aik.analyze(img, explicit))
    # Region and exclusion combine: everything excluded -> not measured.
    h, w = img.shape[:2]
    empty = aik.AnalysisConfig(glare_region=ref, glare_exclude=(0, 0, w, h))
    assert aik.analyze(img, empty).to_dict()["quality"]["glare"]["verdict"] == "not_measured"
    with pytest.raises(aik.InvalidParameterError):
        aik.AnalysisConfig(marker_glare_margin=0.5)


def test_blur_on_markers_and_blur_region_in_analysis_config() -> None:
    img = view_plane(render_plane()).frame
    base = aik.analyze(img, aik.AnalysisConfig(marker_layout=marker_layout()))
    assert base.to_dict()["quality"]["blur"]["region"] is False
    cfg = aik.AnalysisConfig(marker_layout=marker_layout(), blur_on_markers=True)
    d = aik.analyze(img, cfg).to_dict()["quality"]["blur"]
    assert d["region"] is True
    assert d["verdict"] == "pass"
    soft = cv2.GaussianBlur(img, (0, 0), 2.5)
    soft_d = aik.analyze(soft, cfg).to_dict()["quality"]["blur"]
    if soft_d["region"]:  # markers still found: their edges read as blurred
        assert soft_d["verdict"] == "fail"
    explicit = aik.AnalysisConfig(blur_region=(0, 0, 50, 50))
    assert aik.analyze(img, explicit).to_dict()["quality"]["blur"]["region"] is True


def test_regions_in_plane_coordinates_are_placed_through_the_pose() -> None:
    """Downstream request (D-047): white reference and colour regions in plane units."""
    from aiimagekit.geometry import PlaneRegion, apply_homography

    canvas = render_plane()
    s = 4.0  # canvas px per mm (tests/synth.py)
    canvas[round(80 * s) : round(110 * s), round(100 * s) : round(140 * s)] = (40, 160, 220)
    view = view_plane(canvas)
    plane_patch = PlaneRegion.rect(105, 85, 30, 20)  # inside the painted patch, mm
    corners_px = apply_homography(view.plane_to_frame, plane_patch.points)
    x0, y0 = np.floor(corners_px.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners_px.max(axis=0)).astype(int)
    by_px = aik.AnalysisConfig(regions={"patch": (int(x0) + 3, int(y0) + 3, 10, 10)})
    cfg = aik.AnalysisConfig(
        marker_layout=marker_layout(),
        regions={"patch": plane_patch},
        white_reference=PlaneRegion.rect(10, 50, 8, 8),
    )
    d = aik.analyze(view.frame, cfg).to_dict()
    lab = d["color"]["regions"]["patch"]["mean_lab"]
    ref = aik.analyze(view.frame, by_px).to_dict()["color"]["regions"]["patch"]["mean_lab"]
    assert np.allclose(lab, ref, atol=1.0)
    assert d["color"]["white_reference"] is not None
    assert "geometry.region_unmapped" not in {f["code"] for f in d["findings"]}
    assert x1 > x0
    assert y1 > y0


def test_plane_regions_without_a_pose_are_not_measured() -> None:
    from aiimagekit.geometry import PlaneRegion

    img = detailed_bgr(3)
    cfg = aik.AnalysisConfig(
        marker_layout=marker_layout(),  # no markers in this image
        regions={"a": PlaneRegion.rect(0, 0, 10, 10), "b": (0, 0, 10, 10)},
        white_reference=PlaneRegion.rect(0, 0, 10, 10),
        glare_region=PlaneRegion.rect(0, 0, 10, 10),
    )
    ctx = aik.analyze(img, cfg)
    d = ctx.to_dict()
    assert d["color"]["regions"]["a"] is None
    assert d["color"]["regions"]["b"] is not None
    assert d["color"]["white_reference"] is None
    assert d["color"]["verdict"] == "not_measured"
    assert d["quality"]["glare"]["verdict"] == "not_measured"
    msgs = [f.message for f in ctx.findings if f.code == "geometry.region_unmapped"]
    assert msgs
    assert "regions.a" in msgs[0]
    assert "white_reference" in msgs[0]
    assert not aik.validate_context(d)
    with pytest.raises(aik.InvalidParameterError):
        PlaneRegion(((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(aik.InvalidParameterError):
        PlaneRegion.rect(0, 0, 0, 5)
