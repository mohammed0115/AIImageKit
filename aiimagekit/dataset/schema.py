"""JSON Schema of ``DatasetIndex.to_dict()`` and a structural validator (no dependency)."""

from __future__ import annotations

from typing import Any

from ..guidance import GUIDANCE_JSON_SCHEMA, validate_guidance
from .model import (
    LAYOUTS,
    PROBLEM_CODES,
    RECORD_FIELDS,
    SCHEMA_ID,
    SCHEMA_VERSION,
    SEVERITIES,
    SOURCES,
    STATUSES,
)

_STR_OR_NULL: dict[str, Any] = {"type": ["string", "null"]}
_INT_OR_NULL: dict[str, Any] = {"type": ["integer", "null"], "minimum": 0}
_COUNTS: dict[str, Any] = {"type": "object", "additionalProperties": {"type": "integer"}}

#: Types of the record fields (``None`` allowed except for ``relpath``, ``status``,
#: ``extension``).
_RECORD_PROPERTIES: dict[str, Any] = {
    "image_id": {"type": ["string", "null"], "pattern": "^[0-9a-f]{64}$"},
    "relpath": {"type": "string", "minLength": 1},
    "label": _STR_OR_NULL,
    "split": _STR_OR_NULL,
    "group": _STR_OR_NULL,
    "status": {"enum": list(STATUSES)},
    "format": _STR_OR_NULL,
    "extension": {"type": "string"},
    "bytes": _INT_OR_NULL,
    "width": _INT_OR_NULL,
    "height": _INT_OR_NULL,
    "mode": _STR_OR_NULL,
    "channels": _INT_OR_NULL,
}
assert tuple(_RECORD_PROPERTIES) == RECORD_FIELDS

#: JSON Schema (draft 2020-12) of ``DatasetIndex.to_dict()``. A ``to_jsonl`` file holds the
#: same objects split over lines: the header (everything but ``records`` and ``problems``),
#: then one record or problem per line, each with an extra ``"type"`` key.
JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{SCHEMA_ID}/{SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "layout",
        "label_source",
        "split_source",
        "truncated",
        "records",
        "problems",
    ],
    "properties": {
        "schema": {"const": SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "library_version": {"type": "string"},
        "layout": {"enum": list(LAYOUTS)},
        "layout_reasons": {"type": "array", "items": {"type": "string"}},
        "label_source": {"enum": list(SOURCES)},
        "split_source": {"enum": list(SOURCES)},
        "truncated": {"type": "boolean"},
        "walk": {"type": "object", "additionalProperties": {"type": "integer"}},
        "settings": {"type": "object"},
        "counts": {
            "type": "object",
            "properties": {
                "records": {"type": "integer"},
                "ok": {"type": "integer"},
                "by_status": _COUNTS,
                "by_label": _COUNTS,
                "by_split": _COUNTS,
                "by_format": _COUNTS,
                "by_problem": _COUNTS,
            },
        },
        "guidance": GUIDANCE_JSON_SCHEMA,
        "caveats": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "message"],
                "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
            },
        },
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "required": list(RECORD_FIELDS),
                "properties": _RECORD_PROPERTIES,
            },
        },
        "problems": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "severity", "relpath", "detail"],
                "properties": {
                    "code": {"enum": sorted(PROBLEM_CODES)},
                    "severity": {"enum": list(SEVERITIES)},
                    "relpath": {"type": "string"},
                    "detail": {"type": "string"},
                },
            },
        },
    },
}


def _type_ok(value: Any, spec: dict[str, Any]) -> bool:
    if "enum" in spec:
        return value in spec["enum"]
    types = spec.get("type", [])
    types = [types] if isinstance(types, str) else types
    checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "null": lambda v: v is None,
        "boolean": lambda v: isinstance(v, bool),
    }
    return any(checks[t](value) for t in types)


def validate_index(data: Any) -> list[str]:
    """Structural check of a ``DatasetIndex.to_dict()`` payload. [] means valid."""
    if not isinstance(data, dict):
        return ["not an object"]
    errors = [f"missing {k}" for k in JSON_SCHEMA["required"] if k not in data]
    if errors:
        return errors
    if "guidance" in data:
        errors += validate_guidance(data["guidance"])
    if data["schema"] != SCHEMA_ID:
        errors.append(f"schema is {data['schema']!r}, expected {SCHEMA_ID!r}")
    version = data["schema_version"]
    if not isinstance(version, str) or version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        errors.append(f"unsupported schema_version {version!r}")
    for key in ("layout", "label_source", "split_source"):
        if data[key] not in JSON_SCHEMA["properties"][key]["enum"]:
            errors.append(f"{key}: unknown value {data[key]!r}")
    if not isinstance(data["truncated"], bool):
        errors.append("truncated: not a boolean")
    if not isinstance(data["records"], list) or not isinstance(data["problems"], list):
        return [*errors, "records and problems must be lists"]
    for i, rec in enumerate(data["records"]):
        if not isinstance(rec, dict):
            errors.append(f"records[{i}]: not an object")
            continue
        for name, spec in _RECORD_PROPERTIES.items():
            if name not in rec:
                errors.append(f"records[{i}]: missing {name}")
            elif not _type_ok(rec[name], spec):
                errors.append(f"records[{i}].{name}: invalid value {rec[name]!r}")
    for i, prob in enumerate(data["problems"]):
        if not isinstance(prob, dict) or prob.get("code") not in PROBLEM_CODES:
            errors.append(f"problems[{i}]: unknown or missing code")
    return errors
