"""Package-level guarantees: no network code, public API importable, no client vocabulary."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

import aiimagekit

PKG = Path(aiimagekit.__file__).resolve().parent
FORBIDDEN_MODULES = {
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "aiohttp",
    "ftplib",
    "smtplib",
    "django",
}
# The library must stay generic: no vocabulary of any client application (OD-D). Only SHA-256
# digests of the lower-cased banned word tokens are stored, so the words never appear in git.
# A token is a maximal run of letters (any script), lower-cased, UTF-8 encoded.
CLIENT_NAME_DIGESTS = frozenset(
    {
        "f78c80bc038ea81ee399e2d1202d92806a66b01f7fc9c3a18293e63fed437aa1",
        "90f41620afef2557914f1d9d3f949553ad663732dbf050b41af8640c90ad30c9",
        "a0cc209acc54c23af5d7af65c84e9fef4234a04b66918a41b77a84be4441774d",
        "eb4abd7505cf22d91e4cfbf41b068666167c1030f97aff173a1a877a24635b2e",
        "bc57e0b4b02f7c58958d83ea2c49880828517648ff8bfbec0998d2c8f3e2517b",
        "1cec7ac811f4586042bff6dbe453ae8560ca4e2827e72f5f63dd65b33e51f70e",
        "c4a2ec68c31dadc2f1d3f0d175c417e700dc1a99ba4f5d44e9c601d2b9b3780f",
        "5200329a22e66409f8d0c8b2f8432aa1fb765db6c82c48f17f239a6f9c6b2742",
        "634e92fa7130dd801e0355d682155b86c9e6be7f6c0085ce0902ff4b6e13e8b9",
    }
)
# Inside the package also no application-framework or deployment vocabulary.
PACKAGE_ONLY_DIGESTS = frozenset(
    {
        "d99cff6fc8a2f1fbc39e1c8f4f9eb28d692c40900bbb3486b426a13da37b79a0",
        "7d8a0838ce8e19b26e45fdd0b72954aac7e712a8d8f0cd7bedca3281217b5c76",
    }
)
_TOKEN = re.compile(r"[^\W\d_]+")
REPO = PKG.parent
_TEXT_SUFFIXES = {".py", ".md", ".toml", ".json", ".txt", ".cfg", ".ini", ".yml", ".yaml"}
_SKIP_DIRS = {".git", "local", "eval_out", "build", "dist", ".venv", "__pycache__"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text("utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module.split(".")[0])
    return out


def test_no_network_or_framework_imports() -> None:
    for f in PKG.rglob("*.py"):
        assert not (_imports(f) & FORBIDDEN_MODULES), f


def _banned_tokens(path: Path, digests: frozenset[str]) -> list[int]:
    """Line numbers of tokens whose digest is banned (the token itself is not reported)."""
    hits = []
    for no, line in enumerate(path.read_text("utf-8", errors="replace").splitlines(), 1):
        for tok in _TOKEN.findall(line.lower()):
            if hashlib.sha256(tok.encode("utf-8")).hexdigest() in digests:
                hits.append(no)
    return hits


def test_no_client_specific_vocabulary() -> None:
    for f in PKG.rglob("*.py"):
        hits = _banned_tokens(f, CLIENT_NAME_DIGESTS | PACKAGE_ONLY_DIGESTS)
        assert not hits, (f, hits)


def test_no_client_names_in_repository_text() -> None:
    if not (REPO / "pyproject.toml").is_file():  # installed wheel, no source tree
        return
    for f in REPO.rglob("*"):
        rel = f.relative_to(REPO).parts
        if any(p in _SKIP_DIRS or p.endswith((".egg-info", "_cache")) for p in rel):
            continue
        if f.is_file() and f.suffix in _TEXT_SUFFIXES:
            hits = _banned_tokens(f, CLIENT_NAME_DIGESTS)
            assert not hits, (f, hits)


def test_public_api() -> None:
    for name in aiimagekit.__all__:
        assert hasattr(aiimagekit, name), name
    assert aiimagekit.__version__
