"""Structured, versioned visual context for people and AI agents."""

from .schema import (
    FINDING_CODES,
    JSON_SCHEMA,
    SCHEMA_ID,
    SCHEMA_VERSION,
    Finding,
    Severity,
    VisualContext,
    validate_context,
)

__all__ = [
    "FINDING_CODES",
    "JSON_SCHEMA",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "Finding",
    "Severity",
    "VisualContext",
    "validate_context",
]
