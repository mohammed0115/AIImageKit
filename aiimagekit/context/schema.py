"""The VisualContext: one JSON-serialisable description of an image for people and AI agents.

Versioning (semantic): ``SCHEMA_VERSION`` MAJOR changes when a field is removed, renamed or
changes meaning; MINOR when fields are added. Consumers should check the major version and
ignore unknown fields. Numbers are plain floats, verdicts are the strings "pass", "fail",
"not_measured"; finding codes are stable identifiers (see ``FINDING_CODES``).

Verdict rule (D-036): a check's own verdict says whether its measurements met their limits.
Section verdicts (``quality``, ``geometry``, ``color``) and the top-level verdict are the worst
over the checks that ran, except that an *advisory* check, one whose failure is reported as a
WARNING finding (noise, white reference, chart-free white balance), does not make them
``fail``; it is listed in the section's ``warnings`` instead. ``not_measured`` always
propagates. So a top-level ``fail`` always comes with at least one ERROR finding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ..core.types import Verdict

SCHEMA_ID = "aiimagekit.visual_context"
SCHEMA_VERSION = "1.5.0"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


#: Every finding code the library can emit, with its meaning.
FINDING_CODES: dict[str, str] = {
    "quality.blur": "image is blurred (re-blur score above limit)",
    "quality.motion_blur": "blur is strongly directional: camera or subject moved",
    "quality.underexposed": "image too dark or shadows crushed",
    "quality.overexposed": "image too bright or highlights clipped",
    "quality.glare": "specular highlights (glare) cover more than the allowed area",
    "quality.noise": "noise level above limit",
    "geometry.no_markers": "a marker layout was given but too few markers were found",
    "geometry.pose_extrapolated": "plane pose rests on few markers: far regions are extrapolated",
    "geometry.pose_inconsistent": (
        "the plane pose disagrees with many detected marker corners (fewer than half are "
        "inliers, or the RMS error over all corners exceeds the inlier threshold): lens "
        "distortion or bad detections; plane measurements are unreliable"
    ),
    "geometry.region_unmapped": (
        "a region was given in plane coordinates but no plane pose was found: it is not "
        "measured (its colour entry is null, glare / blur there are not measured)"
    ),
    "geometry.no_quad": "quadrilateral detection was requested but none was found",
    "color.not_calibrated": "a chart was given but could not be measured",
    "color.calibration_failed": "chart Delta-E after correction exceeds the limit",
    "color.white_reference_failed": "white reference shows a cast, bad exposure or uneven light",
    "color.white_balance_unreliable": (
        "chart-free white balance was not applied or is flagged: the scene does not fit the "
        "estimation method, or the neutral reference is clipped or not uniform"
    ),
    "color.cast_estimated": (
        "chart-free estimate of a colour cast in the light (relative, not a colorimetric value)"
    ),
    "input.warning": "something was changed or assumed while loading the image",
    "input.identifying_metadata": (
        "the file carries metadata that can identify a person, place or device (e.g. GPS); "
        "only the kinds are reported, never the values"
    ),
}


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity.value, "message": self.message}


@dataclass(frozen=True)
class VisualContext:
    """Result of ``aiimagekit.analyze``. ``to_dict()`` is the stable contract."""

    library_version: str
    image: dict[str, Any]
    quality: dict[str, Any]
    geometry: dict[str, Any]
    color: dict[str, Any]
    verdict: Verdict
    findings: tuple[Finding, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "library_version": self.library_version,
            "verdict": self.verdict.value,
            "image": self.image,
            "quality": self.quality,
            "geometry": self.geometry,
            "color": self.color,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False
        )

    def summary(self) -> str:
        """One short plain-language paragraph (English) for logs or an agent prompt."""
        if not self.findings:
            return f"Verdict {self.verdict.value}: no problems found."
        parts = [f"{f.severity.value}: {f.message}" for f in self.findings]
        return f"Verdict {self.verdict.value}. " + "; ".join(parts) + "."


_VERDICTS = ["pass", "fail", "not_measured"]
#: A list of check names (``failing``, ``warnings``).
_NAMES: dict[str, Any] = {"type": "array", "items": {"type": "string"}}

#: JSON Schema (draft 2020-12) of ``VisualContext.to_dict()``, top level and stable parts.
JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{SCHEMA_ID}/{SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "library_version",
        "verdict",
        "image",
        "quality",
        "geometry",
        "color",
        "findings",
    ],
    "properties": {
        "schema": {"const": SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "library_version": {"type": "string"},
        "verdict": {"enum": _VERDICTS},
        "image": {"type": "object", "required": ["width", "height", "source"]},
        "quality": {
            "type": "object",
            "required": ["verdict", "blur", "exposure", "glare", "noise"],
            "properties": {
                "failing": _NAMES,
                "warnings": _NAMES,
            },
        },
        "geometry": {"type": "object", "required": ["verdict", "markers", "plane_pose", "quad"]},
        "color": {
            "type": "object",
            "required": ["verdict", "calibration", "white_reference", "regions"],
            "properties": {
                "warnings": _NAMES,
                "accuracy": {"enum": ["chart", "relative", "uncorrected"]},
                "white_balance": {
                    "type": ["object", "null"],
                    "required": [
                        "source",
                        "adaptation",
                        "verdict",
                        "applied",
                        "illuminant_rgb",
                        "cast_before",
                        "cast_after",
                        "measurements",
                        "warnings",
                        "accuracy",
                    ],
                },
            },
        },
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "severity", "message"],
                "properties": {
                    "code": {"enum": sorted(FINDING_CODES)},
                    "severity": {"enum": [s.value for s in Severity]},
                    "message": {"type": "string"},
                },
            },
        },
    },
}


def validate_context(data: dict[str, Any]) -> list[str]:
    """Structural check of a VisualContext dict (no jsonschema dependency). [] means valid."""
    errors: list[str] = []
    for key in JSON_SCHEMA["required"]:
        if key not in data:
            errors.append(f"missing {key}")
    if errors:
        return errors
    if data["schema"] != SCHEMA_ID:
        errors.append("wrong schema id")
    if not str(data["schema_version"]).startswith("1."):
        errors.append(f"unsupported schema major version {data['schema_version']}")
    if data["verdict"] not in _VERDICTS:
        errors.append("bad verdict")
    for section, spec in JSON_SCHEMA["properties"].items():
        for req in spec.get("required", []):
            if isinstance(data.get(section), dict) and req not in data[section]:
                errors.append(f"missing {section}.{req}")
    for f in data["findings"]:
        if f.get("code") not in FINDING_CODES:
            errors.append(f"unknown finding code {f.get('code')!r}")
        if f.get("severity") not in [s.value for s in Severity]:
            errors.append("bad finding severity")
    wb = data["color"].get("white_balance") if isinstance(data["color"], dict) else None
    if isinstance(wb, dict):
        wb_spec = JSON_SCHEMA["properties"]["color"]["properties"]["white_balance"]
        for req in wb_spec["required"]:
            if req not in wb:
                errors.append(f"missing color.white_balance.{req}")
        if wb.get("verdict") not in _VERDICTS:
            errors.append("bad color.white_balance.verdict")
    for section in ("quality", "geometry", "color"):
        v = data[section].get("verdict") if isinstance(data[section], dict) else None
        if v not in _VERDICTS:
            errors.append(f"bad {section}.verdict")
    return errors
