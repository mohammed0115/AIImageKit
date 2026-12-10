"""JSON Schema of the records sidecar (``schema.json``) and a structural validator."""

from __future__ import annotations

import re
from typing import Any

from ..guidance import GUIDANCE_JSON_SCHEMA, validate_guidance
from .records import (
    CSV_DIALECT,
    DTYPES,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    ROLES,
    SINGLE_ROLES,
)

_SHA256: dict[str, Any] = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
_TEXT: dict[str, Any] = {"type": "string"}
_FILE_NAME: dict[str, Any] = {"type": "string", "pattern": r"^[A-Za-z0-9._-]+$"}
_INT: dict[str, Any] = {"type": "integer", "minimum": 0}
_FLAG: dict[str, Any] = {"type": "boolean"}

_COLUMN: dict[str, Any] = {
    "type": "object",
    "required": ["name", "role", "dtype", "nullable", "description", "family", "normalisation"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "role": {"enum": list(ROLES)},
        "dtype": {"enum": list(DTYPES)},
        "nullable": _FLAG,
        "description": _TEXT,
        "family": {"type": ["string", "null"]},
        "normalisation": {"type": ["string", "null"]},
    },
    "additionalProperties": False,
}

#: JSON Schema (draft 2020-12) of the sidecar ``schema.json`` written next to
#: ``records.csv``. ``validate_records_schema`` also checks what a JSON Schema cannot say
#: simply (one ``id`` column, a feature column iff its name starts with ``feat.``, ...).
RECORDS_SIDECAR_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{RECORDS_SCHEMA_ID}/{RECORDS_SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "producer",
        "index_fingerprint",
        "rows",
        "files",
        "csv",
        "columns",
        "feature_families",
        "settings",
        "excluded",
        "index_truncated",
        "qa_truncated",
    ],
    "properties": {
        "schema": {"const": RECORDS_SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "producer": {
            "type": "object",
            "required": ["name", "version"],
            "properties": {"name": _TEXT, "version": _TEXT},
        },
        "index_fingerprint": _SHA256,
        "rows": _INT,
        "files": {
            "type": "object",
            "required": ["csv", "parquet"],
            "properties": {
                "csv": {
                    "type": "object",
                    "required": ["name", "sha256", "bytes"],
                    "properties": {"name": _FILE_NAME, "sha256": _SHA256, "bytes": _INT},
                },
                "parquet": {"anyOf": [_FILE_NAME, {"type": "null"}]},
            },
        },
        "csv": {"const": CSV_DIALECT},
        "columns": {"type": "array", "minItems": 1, "items": _COLUMN},
        "feature_families": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "dims", "description", "normalisation"],
                "properties": {
                    "name": _TEXT,
                    "dims": {"type": "integer", "minimum": 1},
                    "description": _TEXT,
                    "normalisation": _TEXT,
                },
            },
        },
        "settings": {
            "type": "object",
            "required": ["features", "include_quality_as_features"],
            "properties": {
                "features": {"type": "array", "items": _TEXT},
                "include_quality_as_features": _FLAG,
            },
        },
        "excluded": {"type": "object", "additionalProperties": _INT},
        "index_truncated": _FLAG,
        "qa_truncated": _FLAG,
        "guidance": GUIDANCE_JSON_SCHEMA,
        "caveats": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "message"],
                "properties": {"code": _TEXT, "message": _TEXT},
            },
        },
        "next_steps": {"type": "array", "items": _TEXT},
    },
}

_SHA = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _check_column(i: int, col: Any) -> list[str]:
    if not isinstance(col, dict):
        return [f"columns[{i}]: not an object"]
    missing = [k for k in _COLUMN["required"] if k not in col]
    if missing:
        return [f"columns[{i}]: missing {k}" for k in missing]
    errors = [f"columns[{i}]: unknown key {k!r}" for k in col if k not in _COLUMN["properties"]]
    name, role = col["name"], col["role"]
    if not isinstance(name, str) or not name:
        errors.append(f"columns[{i}]: name must be a non-empty string")
        name = ""
    if role not in ROLES:
        errors.append(f"columns[{i}] {name!r}: role {role!r} not in {list(ROLES)}")
    if col["dtype"] not in DTYPES:
        errors.append(f"columns[{i}] {name!r}: dtype {col['dtype']!r} not in {list(DTYPES)}")
    if not isinstance(col["nullable"], bool):
        errors.append(f"columns[{i}] {name!r}: nullable must be a boolean")
    if not isinstance(col["description"], str):
        errors.append(f"columns[{i}] {name!r}: description must be a string")
    is_feature = role == "feature"
    if is_feature != name.startswith("feat."):
        errors.append(f"columns[{i}] {name!r}: role feature iff the name starts with 'feat.'")
    for key in ("family", "normalisation"):
        value = col[key]
        if is_feature and (not isinstance(value, str) or not value):
            errors.append(f"columns[{i}] {name!r}: a feature needs a {key}")
        if not is_feature and value is not None:
            errors.append(f"columns[{i}] {name!r}: {key} only for features (null)")
    if is_feature and col["dtype"] != "float64":
        errors.append(f"columns[{i}] {name!r}: features are float64")
    return errors


def validate_records_schema(data: Any) -> list[str]:
    """Check a records sidecar (``schema.json`` content). [] means valid.

    Besides the structure: roles and dtypes from the closed sets, unique column names,
    exactly one ``id`` column (non-null string) and at most one ``path``, ``target``,
    ``group``, ``split`` column, ``feature`` exactly for names starting with ``feat.`` (with
    family and normalisation, float64), and ``feature_families`` matching the columns."""
    if not isinstance(data, dict):
        return ["not an object"]
    errors = [f"missing {k}" for k in RECORDS_SIDECAR_SCHEMA["required"] if k not in data]
    if errors:
        return errors
    if "guidance" in data:
        errors += validate_guidance(data["guidance"])
    if data["schema"] != RECORDS_SCHEMA_ID:
        errors.append(f"schema is {data['schema']!r}, expected {RECORDS_SCHEMA_ID!r}")
    version = data["schema_version"]
    major = RECORDS_SCHEMA_VERSION.split(".")[0]
    if not isinstance(version, str) or version.split(".")[0] != major:
        errors.append(f"unsupported schema_version {version!r}")
    producer = data["producer"]
    if not isinstance(producer, dict) or not all(
        isinstance(producer.get(k), str) for k in ("name", "version")
    ):
        errors.append("producer: needs name and version strings")
    if not isinstance(data["index_fingerprint"], str) or not _SHA.match(data["index_fingerprint"]):
        errors.append("index_fingerprint: not a SHA-256 hex string")
    if not _is_int(data["rows"]):
        errors.append("rows: not a non-negative integer")
    for key in ("index_truncated", "qa_truncated"):
        if not isinstance(data[key], bool):
            errors.append(f"{key}: not a boolean")
    files = data["files"]
    csv_file = files.get("csv") if isinstance(files, dict) else None
    if (
        not isinstance(csv_file, dict)
        or not isinstance(csv_file.get("name"), str)
        or not _NAME.match(csv_file["name"])
        or not isinstance(csv_file.get("sha256"), str)
        or not _SHA.match(csv_file["sha256"])
        or not _is_int(csv_file.get("bytes"))
    ):
        errors.append("files.csv: needs a plain file name, sha256 and bytes")
    parquet = files.get("parquet") if isinstance(files, dict) else None
    if parquet is not None and (not isinstance(parquet, str) or not _NAME.match(parquet)):
        errors.append("files.parquet: a plain file name or null")
    if data["csv"] != CSV_DIALECT:
        errors.append("csv: unknown CSV dialect")
    excluded = data["excluded"]
    if not isinstance(excluded, dict) or not all(_is_int(v) for v in excluded.values()):
        errors.append("excluded: an object of non-negative integers")
    settings = data["settings"]
    if (
        not isinstance(settings, dict)
        or not isinstance(settings.get("features"), list)
        or not isinstance(settings.get("include_quality_as_features"), bool)
    ):
        errors.append("settings: needs features (list) and include_quality_as_features")

    columns = data["columns"]
    if not isinstance(columns, list) or not columns:
        return [*errors, "columns: a non-empty list"]
    for i, col in enumerate(columns):
        errors += _check_column(i, col)
    if errors:
        return errors
    names = [c["name"] for c in columns]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        errors.append(f"columns: repeated names {dup}")
    for role in SINGLE_ROLES:
        n = sum(1 for c in columns if c["role"] == role)
        if role == "id" and n != 1:
            errors.append(f"columns: exactly one id column, found {n}")
        elif n > 1:
            errors.append(f"columns: at most one {role} column, found {n}")
    for c in columns:
        if c["role"] == "id" and (c["dtype"] != "string" or c["nullable"]):
            errors.append(f"column {c['name']!r}: the id column is a non-null string")
    fams = data["feature_families"]
    if not isinstance(fams, list) or not all(isinstance(f, dict) for f in fams):
        return [*errors, "feature_families: a list of objects"]
    dims: dict[str, int] = {}
    for c in columns:
        if c["role"] == "feature":
            dims[c["family"]] = dims.get(c["family"], 0) + 1
    declared = {f.get("name"): f.get("dims") for f in fams}
    if declared != dims:
        errors.append(f"feature_families {declared} do not match the feature columns {dims}")
    return errors
