"""Exposure status -> findings (code, message template)."""

from __future__ import annotations

EXPOSURE_FINDINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "under": (("quality.underexposed", "too dark (mean luma {mean:.1f})"),),
    "over": (("quality.overexposed", "too bright or clipped (mean luma {mean:.1f})"),),
    "under_and_over": (
        ("quality.underexposed", "shadows crushed (mean luma {mean:.1f})"),
        ("quality.overexposed", "highlights clipped (mean luma {mean:.1f})"),
    ),
}
