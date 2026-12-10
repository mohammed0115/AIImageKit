"""Evaluate a folder of real photos: VisualContext per image + optional human expectations.

For each image ``name.ext`` an optional sidecar ``name.expect.json`` maps dotted paths of the
VisualContext dict to the value a human expects, e.g. ``{"quality.blur.verdict": "fail"}``.
Results are written as JSON; nothing is sent anywhere. Used by ``tools/evaluate_folder.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .analyze import AnalysisConfig, analyze
from .core.exceptions import AIImageKitError

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"})


def dotted_get(data: Any, path: str) -> Any:
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise KeyError(path)
    return cur


@dataclass(frozen=True)
class ImageResult:
    name: str
    context: dict[str, Any] | None
    error: str | None
    checks: tuple[tuple[str, Any, Any, bool], ...]  # (path, expected, got, ok)

    @property
    def ok(self) -> bool:
        return self.error is None and all(c[3] for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping: the context dict (or ``None``), the error and the checks."""
        return {
            "name": self.name,
            "context": self.context,
            "error": self.error,
            "checks": [list(c) for c in self.checks],
            "ok": self.ok,
        }


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def evaluate_image(path: Path, config: AnalysisConfig | None = None) -> ImageResult:
    """Analyse one image and compare the result with the values in its optional
    ``<name>.expect.json`` sidecar; a library error becomes ``error`` instead of raising."""
    expect_file = path.with_suffix(".expect.json")
    expect: dict[str, Any] = (
        json.loads(expect_file.read_text("utf-8")) if expect_file.exists() else {}
    )
    try:
        ctx = analyze(path, config).to_dict()
    except AIImageKitError as exc:
        return ImageResult(path.name, None, f"{type(exc).__name__}: {exc}", ())
    checks = []
    for key, want in sorted(expect.items()):
        try:
            got = dotted_get(ctx, key)
        except KeyError:
            got = "<missing>"
        checks.append((key, want, got, got == want))
    return ImageResult(path.name, ctx, None, tuple(checks))


def evaluate_folder(
    folder: Path, out: Path | None = None, config: AnalysisConfig | None = None
) -> list[ImageResult]:
    """Evaluate every image of ``folder`` (not recursive); with ``out``, write one JSON
    result per image and ``summary.json`` there."""
    results = [evaluate_image(p, config) for p in list_images(folder)]
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for r in results:
            (out / f"{r.name}.json").write_text(
                json.dumps(
                    {"context": r.context, "error": r.error, "checks": [list(c) for c in r.checks]},
                    indent=1,
                    sort_keys=True,
                ),
                "utf-8",
            )
        summary = {
            "n_images": len(results),
            "n_errors": sum(r.error is not None for r in results),
            "n_with_expectations": sum(bool(r.checks) for r in results),
            "n_expectations_failed": sum(not c[3] for r in results for c in r.checks),
            "verdicts": {r.name: (r.context or {}).get("verdict", "error") for r in results},
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), "utf-8")
    return results
