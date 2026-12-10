"""Architecture layering (CORE-04): subpackages import only the layers below them."""

from __future__ import annotations

import ast
from pathlib import Path

import aiimagekit

PKG = Path(aiimagekit.__file__).resolve().parent

#: subpackage -> subpackages it may import (itself always allowed). Top-level modules
#: (``analyze``, ``evaluate``) are the facade and may import everything; ``guidance`` is a
#: leaf (the wording table) that imports nothing from the package.
ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "io": {"core"},
    "quality": {"core"},
    "geometry": {"core"},
    "context": {"core", "guidance"},
    "color": {"core", "geometry"},
    "enhance": {"core", "quality", "color"},
    "features": {"core", "color"},
    "dataset": {"core", "io", "quality", "features", "_version", "guidance"},
    # The registry describes every operation, so it sits on top (like the facade).
    "capabilities": {
        "core",
        "io",
        "quality",
        "features",
        "dataset",
        "context",
        "analyze",
        "evaluate",
        "_version",
    },
}


def _targets(source: str, sub: str) -> set[str]:
    """Subpackages of aiimagekit imported by a module of ``sub`` (relative and absolute)."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and node.module.startswith("aiimagekit."):
                out.add(node.module.split(".")[1])
            elif node.level == 1:
                out.add(sub)
            elif node.level == 2:
                if node.module:
                    out.add(node.module.split(".")[0])
                else:
                    out |= {a.name for a in node.names}
            elif node.level > 2:
                out.add("<outside>")
        elif isinstance(node, ast.Import):
            out |= {a.name.split(".")[1] for a in node.names if a.name.startswith("aiimagekit.")}
    return out


def test_every_subpackage_has_a_layer() -> None:
    subs = {p.name for p in PKG.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    assert subs == set(ALLOWED)


def test_subpackages_respect_layers() -> None:
    bad = []
    for sub, allowed in ALLOWED.items():
        for path in (PKG / sub).rglob("*.py"):
            extra = _targets(path.read_text("utf-8"), sub) - allowed - {sub}
            if extra:
                bad.append(f"{path.relative_to(PKG)} imports {sorted(extra)}")
    assert bad == []


def test_layering_check_sees_violations() -> None:
    """The checker itself: upward imports in every spelling are caught."""
    assert _targets("from ..quality import assess_quality\n", "core") == {"quality"}
    assert _targets("from .. import geometry\n", "core") == {"geometry"}
    assert _targets("import aiimagekit.color.chart\n", "io") == {"color"}
    assert _targets("from aiimagekit.io import load_image\n", "core") == {"io"}
    assert _targets("from .types import Verdict\n", "core") == {"core"}


def test_guidance_is_a_leaf() -> None:
    """The wording table imports nothing from the package, so every layer may use it."""
    source = (PKG / "guidance.py").read_text("utf-8")
    assert _targets(source, "guidance") == set()
