"""The facade: one call from an image (file, bytes, stream or array) to a VisualContext."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ._version import __version__
from .color.chart import (
    CalibrationThresholds,
    ColorChart,
    CorrectionModel,
    calibrate,
    sample_chart,
)
from .color.illuminant import (
    IlluminantMethod,
    IlluminantParams,
    IlluminantThresholds,
    estimate_all,
    method_spread_deg,
)
from .color.measure import (
    WhiteReferenceThresholds,
    check_white_reference,
    measure_region,
)
from .color.white_balance import (
    Adaptation,
    WhiteBalanceResult,
    WhiteBalanceThresholds,
    white_balance,
)
from .context.schema import Finding, Severity, VisualContext
from .core.exceptions import InvalidParameterError
from .core.limits import LoadLimits
from .core.types import BoolArray, Region, Verdict, advisory, as_bgr, region_mask, worst
from .exposure_names import EXPOSURE_FINDINGS
from .geometry.homography import apply_homography, local_scale
from .geometry.markers import (
    DetectedMarker,
    MarkerDetectorSettings,
    MarkerLayout,
    PlanePose,
    detect_markers,
    estimate_plane_pose,
)
from .geometry.quad import QuadDetection, detect_quad
from .geometry.regions import PlaneRegion
from .io.loader import LoadedImage, Source, load_image
from .quality.report import QualityThresholds, assess_quality

MOTION_ANISOTROPY = 0.15


@dataclass(frozen=True)
class WhiteBalanceSettings:
    """Chart-free white balance in ``analyze`` (OD-B). Results are relative, never absolute.

    With ``reference_region`` (a neutral surface: white/grey paper, card, plain wall) the
    light is measured there; otherwise ``method`` estimates it from the scene statistics.
    """

    method: IlluminantMethod = IlluminantMethod.GREY_WORLD
    reference_region: Region | None = None
    adaptation: Adaptation = Adaptation.VON_KRIES
    #: Also run every estimation method and report their largest disagreement.
    compare_methods: bool = True
    #: Measure ``regions`` after white balance when no chart correction is available.
    apply_to_regions: bool = False
    #: Estimate path with ``compare_methods``: when the methods disagree by more than this
    #: (degrees), at least one assumption is broken; the section becomes not_measured.
    max_method_spread_deg: float = 5.0
    #: Emit the INFO finding ``color.cast_estimated`` above this C* of the cast.
    report_cast_above: float = 4.0
    thresholds: WhiteBalanceThresholds = field(default_factory=WhiteBalanceThresholds)
    illuminant_thresholds: IlluminantThresholds = field(default_factory=IlluminantThresholds)
    params: IlluminantParams = field(default_factory=IlluminantParams)


@dataclass(frozen=True)
class AnalysisConfig:
    """What to analyse and with which limits. Everything optional except quality."""

    limits: LoadLimits = field(default_factory=LoadLimits)
    quality: QualityThresholds = field(default_factory=QualityThresholds)
    #: Image-pixel region (mask or ``(x, y, width, height)``) the glare check is limited to:
    #: the surface of interest, or ``~subject_mask`` to leave out a white subject. The glare
    #: fraction is then relative to the region. ``None``: the whole image.
    glare_region: AnyRegion | None = None
    #: Image-pixel region left out of the glare check (mask or rectangle), on top of
    #: ``glare_region``.
    glare_exclude: AnyRegion | None = None
    #: Leave out of the glare check what ``analyze`` already knows is bright on purpose: the
    #: ``white_reference`` region and every detected marker with its white quiet zone
    #: (the marker square scaled by ``marker_glare_margin`` about its centre). D-043.
    exclude_known_from_glare: bool = True
    marker_glare_margin: float = 1.5
    #: Image-pixel region (mask or rectangle) the blur score is measured in (D-044).
    blur_region: AnyRegion | None = None
    #: Measure blur on the detected markers (each scaled by 1.3 about its centre, so their
    #: outer edge is included): sharp, high-contrast content by design, useful when the
    #: subject is plain or smooth. Ignored when no marker is found or ``blur_region`` is set.
    blur_on_markers: bool = False
    #: Marker positions on the plane of interest (enables plane pose / colour chart).
    marker_layout: MarkerLayout | None = None
    #: ArUco detector parameters (D-045).
    marker_detector: MarkerDetectorSettings = field(default_factory=MarkerDetectorSettings)
    min_markers: int = 2
    #: Below this many markers the pose is flagged as extrapolated.
    well_supported_markers: int = 3
    detect_quad: bool = False
    #: Chart in the same plane coordinates as ``marker_layout``.
    chart: ColorChart | None = None
    correction_model: CorrectionModel = CorrectionModel.MATRIX
    calibration: CalibrationThresholds = field(default_factory=CalibrationThresholds)
    #: Regions whose colour to report (after chart correction when available). Every region
    #: field takes image pixels (mask or ``(x, y, w, h)``) or a ``PlaneRegion`` in the marker
    #: layout's units, placed through the plane pose (D-047).
    regions: Mapping[str, AnyRegion] = field(default_factory=dict)
    white_reference: AnyRegion | None = None
    white_thresholds: WhiteReferenceThresholds = field(default_factory=WhiteReferenceThresholds)
    #: Chart-free white balance (optional; never needed for the default path).
    white_balance: WhiteBalanceSettings | None = None

    def __post_init__(self) -> None:
        if not 1.0 <= self.marker_glare_margin <= 4.0:
            raise InvalidParameterError("marker_glare_margin must be in [1, 4]")


MARKER_BLUR_SCALE = 1.3

#: An image region, or a region in plane units placed through the marker pose (D-047).
AnyRegion = Region | PlaneRegion


@dataclass(frozen=True)
class _Placed:
    """The configuration's regions in image pixels."""

    glare_region: Region | None
    glare_exclude: Region | None
    blur_region: Region | None
    white_reference: Region | None


def _place(
    name: str,
    region: AnyRegion | None,
    pose: PlanePose | None,
    hw: tuple[int, int],
    unmapped: list[str],
) -> Region | None:
    """Image region for ``region``; a plane region without a pose is recorded in
    ``unmapped`` and becomes an empty mask (nothing can be judged there)."""
    if region is None or not isinstance(region, PlaneRegion):
        return region
    if pose is None:
        unmapped.append(name)
        return np.zeros(hw, dtype=bool)
    return region.to_image_mask(pose.plane_to_image, hw)


def _marker_mask(hw: tuple[int, int], found: list[DetectedMarker], scale: float) -> BoolArray:
    canvas = np.zeros(hw, dtype=np.uint8)
    for m in found:
        c = m.corners.mean(axis=0)
        poly = c + (m.corners - c) * scale
        cv2.fillPoly(canvas, [np.round(poly).astype(np.int32)], 1)
    out: BoolArray = canvas.astype(bool)
    return out


def _blur_region(
    shape: tuple[int, ...], cfg: AnalysisConfig, placed: _Placed, found: list[DetectedMarker]
) -> Region | None:
    if placed.blur_region is not None:
        return placed.blur_region
    if cfg.blur_on_markers and found:
        return _marker_mask((int(shape[0]), int(shape[1])), found, MARKER_BLUR_SCALE)
    return None


def _glare_mask(
    shape: tuple[int, ...], cfg: AnalysisConfig, placed: _Placed, found: list[DetectedMarker]
) -> Region | None:
    """The glare region of ``cfg``: ``glare_region`` minus ``glare_exclude`` minus (when
    ``exclude_known_from_glare``) the white reference and the detected markers with margin.
    None when nothing restricts the check."""
    hw = (int(shape[0]), int(shape[1]))
    out: BoolArray | None = (
        None if placed.glare_region is None else region_mask(hw, placed.glare_region)
    )
    drop = np.zeros(hw, dtype=bool)
    if placed.glare_exclude is not None:
        drop |= region_mask(hw, placed.glare_exclude)
    if cfg.exclude_known_from_glare:
        if placed.white_reference is not None:
            drop |= region_mask(hw, placed.white_reference)
        if found:
            drop |= _marker_mask(hw, found, cfg.marker_glare_margin)
    if not drop.any():
        return out
    base = np.ones(hw, dtype=bool) if out is None else out
    result: BoolArray = base & ~drop
    return result


def _image_section(bgr: npt.NDArray[Any], loaded: LoadedImage | None) -> dict[str, Any]:
    src: dict[str, Any] = (
        loaded.to_dict() if loaded is not None else {"source_format": "array", "warnings": []}
    )
    return {"width": int(bgr.shape[1]), "height": int(bgr.shape[0]), "source": src}


def _quality_findings(q: Any) -> list[Finding]:
    out: list[Finding] = []
    if q.blur.verdict is Verdict.FAIL:
        out.append(
            Finding(
                "quality.blur",
                Severity.ERROR,
                f"blurred (score {q.blur.score.value:.3f} > {q.blur.score.limit})",
            )
        )
        if q.blur.anisotropy > MOTION_ANISOTROPY:
            out.append(
                Finding(
                    "quality.motion_blur",
                    Severity.WARNING,
                    f"directional blur near {q.blur.worst_direction_deg} deg",
                )
            )
    status = q.exposure.status
    for code, msg in EXPOSURE_FINDINGS.get(status.value, ()):
        out.append(Finding(code, Severity.ERROR, msg.format(mean=q.exposure.mean_luma)))
    if q.glare.verdict is Verdict.FAIL:
        out.append(
            Finding(
                "quality.glare",
                Severity.ERROR,
                f"glare on {100 * q.glare.fraction.value:.2f}% of the "
                f"{'glare region' if q.glare.region else 'image'} "
                f"in {q.glare.n_regions} region(s)",
            )
        )
    if q.noise.verdict is Verdict.FAIL:
        out.append(
            Finding(
                "quality.noise",
                Severity.WARNING,
                f"noise sigma {q.noise.sigma.value:.2f} grey levels",
            )
        )
    return out


def _white_balance_section(
    bgr: npt.NDArray[np.uint8], ws: WhiteBalanceSettings
) -> tuple[WhiteBalanceResult, dict[str, Any], Verdict, list[Finding]]:
    """Run white balance for the context. Not applied (scene does not fit, reference clipped)
    is NOT_MEASURED here: the image is not at fault, the light just could not be measured.
    The returned verdict is the section's contribution to the colour verdict: white balance
    is advisory (its problems are WARNING findings), so its own FAIL counts as PASS there."""
    wb = white_balance(
        bgr,
        reference_region=ws.reference_region,
        method=ws.method,
        adaptation=ws.adaptation,
        thresholds=ws.thresholds,
        params=ws.params,
        illuminant_thresholds=ws.illuminant_thresholds,
    )
    d = wb.to_dict()
    verdict = advisory(wb.verdict) if wb.applied else Verdict.NOT_MEASURED
    findings: list[Finding] = []
    if ws.compare_methods:
        ests = estimate_all(bgr, None, ws.params, ws.illuminant_thresholds)
        d["method_estimates"] = {m.value: e.to_dict() for m, e in ests.items()}
        spread = method_spread_deg(list(ests.values()))
        d["method_spread_deg"] = None if spread is None else round(spread, 4)
        if (
            wb.applied
            and ws.reference_region is None
            and spread is not None
            and spread > ws.max_method_spread_deg
        ):
            verdict = worst(verdict, Verdict.NOT_MEASURED)
            findings.append(
                Finding(
                    "color.white_balance_unreliable",
                    Severity.WARNING,
                    f"estimation methods disagree by {spread:.1f} deg: the scene breaks at "
                    "least one method's assumption; mark a neutral reference surface",
                )
            )
    if not wb.applied:
        why = "; ".join(wb.warnings) or "light colour could not be measured"
        findings.append(
            Finding("color.white_balance_unreliable", Severity.WARNING, f"white balance: {why}")
        )
    elif wb.verdict is Verdict.FAIL:
        failed = ", ".join(m.name for m in wb.measurements if m.verdict is Verdict.FAIL)
        findings.append(
            Finding(
                "color.white_balance_unreliable",
                Severity.WARNING,
                f"white balance applied but flagged ({failed})",
            )
        )
    if wb.applied and wb.cast_before is not None and wb.cast_before.chroma > ws.report_cast_above:
        c = wb.cast_before
        findings.append(
            Finding(
                "color.cast_estimated",
                Severity.INFO,
                f"colour cast C* {c.chroma:.1f} (a* {c.lab[1]:.1f}, b* {c.lab[2]:.1f}) "
                f"from {wb.source}; chart-free, relative",
            )
        )
    return wb, d, verdict, findings


def analyze(
    source: Source | npt.NDArray[np.uint8], config: AnalysisConfig | None = None
) -> VisualContext:
    """Load (safely) and analyse an image. Arrays are taken as uint8 BGR (or gray)."""
    cfg = config or AnalysisConfig()
    loaded: LoadedImage | None = None
    if isinstance(source, np.ndarray):
        bgr = as_bgr(source)
    else:
        loaded = load_image(source, cfg.limits)
        bgr = loaded.bgr
    findings: list[Finding] = []
    if loaded is not None:
        findings += [Finding("input.warning", Severity.INFO, w) for w in loaded.warnings]
        if loaded.identifying_metadata:
            kinds = ", ".join(sorted(loaded.identifying_metadata))
            findings.append(
                Finding(
                    "input.identifying_metadata",
                    Severity.INFO,
                    f"file carries identifying metadata ({kinds}); values were not read",
                )
            )

    found: list[DetectedMarker] = []
    pose: PlanePose | None = None
    if cfg.marker_layout is not None:
        found = detect_markers(bgr, cfg.marker_layout.dictionary, cfg.marker_detector)
        pose = estimate_plane_pose(found, cfg.marker_layout, cfg.min_markers)
    hw = (int(bgr.shape[0]), int(bgr.shape[1]))
    unmapped: list[str] = []
    white_reference = _place("white_reference", cfg.white_reference, pose, hw, unmapped)
    placed_regions = {
        name: _place(f"regions.{name}", reg, pose, hw, unmapped)
        for name, reg in sorted(cfg.regions.items())
    }
    glare_exclude_unmapped = isinstance(cfg.glare_exclude, PlaneRegion) and pose is None
    placed = _Placed(
        glare_region=_place("glare_region", cfg.glare_region, pose, hw, unmapped),
        glare_exclude=None
        if glare_exclude_unmapped
        else _place("glare_exclude", cfg.glare_exclude, pose, hw, unmapped),
        blur_region=_place("blur_region", cfg.blur_region, pose, hw, unmapped),
        white_reference=white_reference,
    )
    if glare_exclude_unmapped:
        unmapped.append("glare_exclude")
    if unmapped:
        findings.append(
            Finding(
                "geometry.region_unmapped",
                Severity.WARNING,
                "plane-coordinate region(s) without a plane pose, not measured: "
                + ", ".join(unmapped),
            )
        )

    # ---- quality
    q = assess_quality(
        bgr,
        cfg.quality,
        _glare_mask(bgr.shape[:2], cfg, placed, found),
        _blur_region(bgr.shape[:2], cfg, placed, found),
    )
    findings += _quality_findings(q)

    # ---- geometry
    markers_out: list[dict[str, Any]] = []
    geo_verdicts: list[Verdict] = []
    if cfg.marker_layout is not None:
        markers_out = [m.to_dict() for m in found]
        if pose is None:
            geo_verdicts.append(Verdict.NOT_MEASURED)
            known = sum(m.marker_id in cfg.marker_layout.corners for m in found)
            findings.append(
                Finding(
                    "geometry.no_markers",
                    Severity.ERROR,
                    f"{known} layout marker(s) found, need {cfg.min_markers}",
                )
            )
        else:
            geo_verdicts.append(Verdict.PASS)
            if len(pose.marker_ids) < cfg.well_supported_markers:
                findings.append(
                    Finding(
                        "geometry.pose_extrapolated",
                        Severity.WARNING,
                        f"pose from {len(pose.marker_ids)} marker(s) only",
                    )
                )
            if pose.inconsistent:
                findings.append(
                    Finding(
                        "geometry.pose_inconsistent",
                        Severity.WARNING,
                        f"pose fits {pose.n_inliers} of {pose.n_points} corners within "
                        f"{pose.ransac_px:.1f} px; RMS over all corners {pose.rms_all_px:.1f} px",
                    )
                )
    quad: QuadDetection | None = None
    if cfg.detect_quad:
        quad = detect_quad(bgr)
        geo_verdicts.append(Verdict.PASS if quad is not None else Verdict.NOT_MEASURED)
        if quad is None:
            findings.append(
                Finding("geometry.no_quad", Severity.WARNING, "no dominant quadrilateral found")
            )
    pose_dict: dict[str, Any] | None = None
    if pose is not None:
        pose_dict = pose.to_dict()
        centre = apply_homography(
            np.linalg.inv(pose.plane_to_image), [[bgr.shape[1] / 2, bgr.shape[0] / 2]]
        )
        pose_dict["px_per_unit_at_image_centre"] = round(
            float(local_scale(pose.plane_to_image, centre)[0]), 6
        )
    geometry = {
        "verdict": worst(*geo_verdicts).value if geo_verdicts else Verdict.NOT_MEASURED.value,
        "requested": {"markers": cfg.marker_layout is not None, "quad": cfg.detect_quad},
        "markers": markers_out,
        "plane_pose": pose_dict,
        "quad": None if quad is None else quad.to_dict(),
    }

    # ---- colour
    color_verdicts: list[Verdict] = []
    calib_dict: dict[str, Any] | None = None
    correction = None
    if cfg.chart is not None:
        if pose is None:
            color_verdicts.append(Verdict.NOT_MEASURED)
            findings.append(
                Finding(
                    "color.not_calibrated",
                    Severity.ERROR,
                    "chart given but its position is unknown (no plane pose)",
                )
            )
        else:
            rep = calibrate(
                sample_chart(bgr, cfg.chart, pose.plane_to_image),
                cfg.chart,
                cfg.correction_model,
                cfg.calibration,
            )
            calib_dict = rep.to_dict()
            correction = rep.correction
            color_verdicts.append(rep.verdict)
            if rep.verdict is Verdict.NOT_MEASURED:
                findings.append(
                    Finding(
                        "color.not_calibrated",
                        Severity.ERROR,
                        "; ".join(rep.notes) or "chart not measurable",
                    )
                )
            elif rep.verdict is Verdict.FAIL:
                findings.append(
                    Finding(
                        "color.calibration_failed",
                        Severity.ERROR,
                        f"dE2000 after correction mean {rep.mean_after.value:.2f}, "
                        f"max {rep.max_after.value:.2f}",
                    )
                )
    white_dict: dict[str, Any] | None = None
    if "white_reference" in unmapped:
        color_verdicts.append(Verdict.NOT_MEASURED)
    elif placed.white_reference is not None:
        wr = check_white_reference(bgr, placed.white_reference, cfg.white_thresholds)
        white_dict = wr.to_dict()
        color_verdicts.append(advisory(wr.verdict))  # failure is a WARNING finding
        if wr.verdict is Verdict.FAIL:
            findings.append(
                Finding(
                    "color.white_reference_failed", Severity.WARNING, "white reference check failed"
                )
            )
    wb_dict: dict[str, Any] | None = None
    wb: WhiteBalanceResult | None = None
    if cfg.white_balance is not None:
        wb, wb_dict, wb_verdict, wb_findings = _white_balance_section(bgr, cfg.white_balance)
        color_verdicts.append(wb_verdict)
        findings += wb_findings
    accuracy = "uncorrected"
    region_correction = correction
    if correction is not None:
        accuracy = "chart"
    elif (
        wb is not None
        and wb.applied
        and cfg.white_balance is not None
        and cfg.white_balance.apply_to_regions
    ):
        region_correction = wb.correction
        accuracy = "relative"
    regions: dict[str, dict[str, Any] | None] = {}
    for name, reg in placed_regions.items():
        if f"regions.{name}" in unmapped or reg is None:
            regions[name] = None  # plane region without a pose: not measured
            continue
        rd = measure_region(bgr, reg, region_correction).to_dict()
        rd["chart_corrected"] = accuracy == "chart"
        rd["white_balanced"] = accuracy == "relative"
        regions[name] = rd
    color_warnings = [
        name
        for name, sec in (("white_reference", white_dict), ("white_balance", wb_dict))
        if sec is not None and sec["verdict"] == Verdict.FAIL.value
    ]
    color = {
        "verdict": worst(*color_verdicts).value if color_verdicts else Verdict.NOT_MEASURED.value,
        "warnings": color_warnings,
        "calibration": calib_dict,
        "white_reference": white_dict,
        "white_balance": wb_dict,
        "accuracy": accuracy,
        "regions": regions,
    }

    # Section verdicts already leave out advisory failures (D-036), so the overall verdict
    # fails only on a check whose failure is an ERROR finding.
    overall = worst(q.verdict, *geo_verdicts, *color_verdicts)
    return VisualContext(
        library_version=__version__,
        image=_image_section(bgr, loaded),
        quality=q.to_dict(),
        geometry=geometry,
        color=color,
        verdict=overall,
        findings=tuple(findings),
    )


__all__ = ["AnalysisConfig", "WhiteBalanceSettings", "analyze"]
