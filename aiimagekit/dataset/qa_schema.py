"""JSON Schema of ``DatasetQA.to_dict()`` and a structural validator (no dependency)."""

from __future__ import annotations

from typing import Any

from ..guidance import GUIDANCE_JSON_SCHEMA, validate_guidance
from .qa_model import (
    LIMIT_CODES,
    LINKS,
    QA_IMAGE_FIELDS,
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    QA_STATUSES,
    QUALITY_CHECKS,
)

_SHA256: dict[str, Any] = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
_SHA256_OR_NULL: dict[str, Any] = {"type": ["string", "null"], "pattern": "^[0-9a-f]{64}$"}
_STR_OR_NULL: dict[str, Any] = {"type": ["string", "null"]}
_NUM_OR_NULL: dict[str, Any] = {"type": ["number", "null"]}
_INT: dict[str, Any] = {"type": "integer", "minimum": 0}
_INT_OR_NULL: dict[str, Any] = {"type": ["integer", "null"], "minimum": 0}
_VERDICT: dict[str, Any] = {"enum": ["pass", "fail", "not_measured", None]}
_COUNTS: dict[str, Any] = {"type": "object", "additionalProperties": {"type": "integer"}}
_STATS: dict[str, Any] = {
    "type": "object",
    "required": ["min", "median", "max"],
    "properties": {"min": _NUM_OR_NULL, "median": _NUM_OR_NULL, "max": _NUM_OR_NULL},
}

_IMAGE_PROPERTIES: dict[str, Any] = {
    "image_id": _SHA256,
    "relpath": {"type": "string", "minLength": 1},
    "n_files": {"type": "integer", "minimum": 1},
    "status": {"enum": list(QA_STATUSES)},
    "detail": {"type": "string"},
    "format": _STR_OR_NULL,
    "mode": _STR_OR_NULL,
    "width": _INT_OR_NULL,
    "height": _INT_OR_NULL,
    "phash": {"type": ["string", "null"], "pattern": "^[0-9a-f]{16}$"},
    "low_detail": {"type": ["boolean", "null"]},
    "cluster_id": _SHA256_OR_NULL,
    "group_id": _SHA256_OR_NULL,
    "blur_score": _NUM_OR_NULL,
    "blur_verdict": _VERDICT,
    "exposure_mean_luma": _NUM_OR_NULL,
    "exposure_status": _STR_OR_NULL,
    "exposure_verdict": _VERDICT,
    "glare_fraction": _NUM_OR_NULL,
    "glare_verdict": _VERDICT,
    "noise_sigma": _NUM_OR_NULL,
    "noise_verdict": _VERDICT,
}
assert tuple(_IMAGE_PROPERTIES) == QA_IMAGE_FIELDS

_LINKS: dict[str, Any] = {"type": "array", "items": {"enum": list(LINKS)}}
_EXAMPLES: dict[str, Any] = {"type": "array", "items": {"type": "string"}}
_QUALITY_ENTRY: dict[str, Any] = {
    "type": "object",
    "required": ["measured", "failed", "median"],
    "properties": {
        "measured": _INT,
        "failed": _INT,
        "median": _NUM_OR_NULL,
        "statuses": _COUNTS,
    },
}

#: JSON Schema (draft 2020-12) of ``DatasetQA.to_dict()``. A ``to_jsonl`` file holds the
#: same objects split over lines: the header (everything but the four lists), then one
#: ``image``, ``class``, ``leak`` or ``label_conflict`` object per line, each with ``"type"``.
QA_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{QA_SCHEMA_ID}/{QA_SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "index_fingerprint",
        "index_files",
        "index_not_usable",
        "index_truncated",
        "labelled",
        "split",
        "hamming_threshold",
        "near_duplicates_complete",
        "pair_checks",
        "method",
        "leaks_total",
        "label_conflicts_total",
        "limits_reached",
        "images",
        "classes",
        "leaks",
        "label_conflicts",
    ],
    "properties": {
        "schema": {"const": QA_SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "library_version": {"type": "string"},
        "index_fingerprint": _SHA256,
        "index_files": _INT,
        "index_not_usable": _INT,
        "index_truncated": {"type": "boolean"},
        "labelled": {"type": "boolean"},
        "split": {"type": "boolean"},
        "hamming_threshold": {"type": "integer", "minimum": 0, "maximum": 64},
        "near_duplicates_complete": {"type": "boolean"},
        "pair_checks": _INT,
        "method": {"type": "string"},
        "leaks_total": _INT,
        "label_conflicts_total": _INT,
        "limits_reached": {"type": "array", "items": {"enum": sorted(LIMIT_CODES)}},
        "settings": {"type": "object"},
        "counts": {"type": "object"},
        "balance": {"type": "object"},
        "guidance": GUIDANCE_JSON_SCHEMA,
        "caveats": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "message"],
                "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
            },
        },
        "next_steps": {"type": "array", "items": {"type": "string"}},
        "images": {
            "type": "array",
            "items": {
                "type": "object",
                "required": list(QA_IMAGE_FIELDS),
                "properties": _IMAGE_PROPERTIES,
            },
        },
        "classes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["label", "counts", "by_split", "size", "formats", "modes", "quality"],
                "properties": {
                    "label": _STR_OR_NULL,
                    "counts": _COUNTS,
                    "by_split": _COUNTS,
                    "size": {
                        "type": "object",
                        "properties": {
                            k: _STATS for k in ("width", "height", "aspect", "megapixels")
                        },
                    },
                    "formats": _COUNTS,
                    "modes": _COUNTS,
                    "quality": {
                        "type": "object",
                        "properties": {k: _QUALITY_ENTRY for k in QUALITY_CHECKS},
                    },
                },
            },
        },
        "leaks": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["group_id", "links", "n_files", "n_images", "by_split", "examples"],
                "properties": {
                    "group_id": _SHA256,
                    "links": _LINKS,
                    "n_files": _INT,
                    "n_images": _INT,
                    "by_split": _COUNTS,
                    "examples": _EXAMPLES,
                },
            },
        },
        "label_conflicts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "cluster_id",
                    "links",
                    "n_files",
                    "n_images",
                    "by_label",
                    "examples",
                ],
                "properties": {
                    "cluster_id": _SHA256,
                    "links": _LINKS,
                    "n_files": _INT,
                    "n_images": _INT,
                    "by_label": _COUNTS,
                    "examples": _EXAMPLES,
                },
            },
        },
    },
}

_FLAGS = ("index_truncated", "labelled", "split", "near_duplicates_complete")
_INTS = (
    "index_files",
    "index_not_usable",
    "hamming_threshold",
    "pair_checks",
    "leaks_total",
    "label_conflicts_total",
)
_LISTS = ("images", "classes", "leaks", "label_conflicts", "limits_reached")


def _type_ok_qa(value: Any, spec: dict[str, Any]) -> bool:
    if "enum" in spec:
        return value in spec["enum"]
    types = spec.get("type", [])
    types = [types] if isinstance(types, str) else types
    checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
        "null": lambda v: v is None,
        "boolean": lambda v: isinstance(v, bool),
    }
    return any(checks[t](value) for t in types)


def validate_qa(data: Any) -> list[str]:
    """Structural check of a ``DatasetQA.to_dict()`` payload. [] means valid."""
    if not isinstance(data, dict):
        return ["not an object"]
    errors = [f"missing {k}" for k in QA_JSON_SCHEMA["required"] if k not in data]
    if errors:
        return errors
    if "guidance" in data:
        errors += validate_guidance(data["guidance"])
    if data["schema"] != QA_SCHEMA_ID:
        errors.append(f"schema is {data['schema']!r}, expected {QA_SCHEMA_ID!r}")
    version = data["schema_version"]
    if not isinstance(version, str) or version.split(".")[0] != QA_SCHEMA_VERSION.split(".")[0]:
        errors.append(f"unsupported schema_version {version!r}")
    for key in _FLAGS:
        if not isinstance(data[key], bool):
            errors.append(f"{key}: not a boolean")
    for key in _INTS:
        if not isinstance(data[key], int) or isinstance(data[key], bool) or data[key] < 0:
            errors.append(f"{key}: not a non-negative integer")
    if any(not isinstance(data[k], list) for k in _LISTS):
        return [*errors, "images, classes, leaks, label_conflicts, limits_reached: lists"]
    for code in data["limits_reached"]:
        if code not in LIMIT_CODES:
            errors.append(f"limits_reached: unknown code {code!r}")
    for i, img in enumerate(data["images"]):
        if not isinstance(img, dict):
            errors.append(f"images[{i}]: not an object")
            continue
        for name, spec in _IMAGE_PROPERTIES.items():
            if name not in img:
                errors.append(f"images[{i}]: missing {name}")
            elif not _type_ok_qa(img[name], spec):
                errors.append(f"images[{i}].{name}: invalid value {img[name]!r}")
    for key, required in (
        ("classes", QA_JSON_SCHEMA["properties"]["classes"]["items"]["required"]),
        ("leaks", QA_JSON_SCHEMA["properties"]["leaks"]["items"]["required"]),
        ("label_conflicts", QA_JSON_SCHEMA["properties"]["label_conflicts"]["items"]["required"]),
    ):
        for i, item in enumerate(data[key]):
            if not isinstance(item, dict):
                errors.append(f"{key}[{i}]: not an object")
                continue
            errors += [f"{key}[{i}]: missing {k}" for k in required if k not in item]
            for link in item.get("links", ()):
                if link not in LINKS:
                    errors.append(f"{key}[{i}]: unknown link {link!r}")
    return errors
