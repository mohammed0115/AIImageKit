"""Capability registry (I5): one machine-readable entry per public operation, built from the
code; coverage, schemas, gates, availability, tool export and calls.

Every image is generated here.
"""

from __future__ import annotations

import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from aiimagekit import capabilities as caps
from aiimagekit import guidance
from aiimagekit.capabilities import availability
from aiimagekit.capabilities.introspect import param_specs, type_schema
from aiimagekit.capabilities.types import CAPABILITY_JSON_SCHEMA
from aiimagekit.context import SCHEMA_ID, SCHEMA_VERSION
from aiimagekit.core import ERROR_CODES, ApprovalRequiredError, InvalidParameterError
from aiimagekit.core.exceptions import UnsupportedFormatError
from aiimagekit.dataset import (
    PROBLEM_CODES,
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    DatasetIndex,
    DatasetQA,
    ImageRecords,
)
from aiimagekit.dataset import SCHEMA_ID as INDEX_ID
from aiimagekit.dataset import SCHEMA_VERSION as INDEX_VERSION

from .synth import detailed_bgr

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_IDS = {
    "image.load",
    "image.analyze",
    "image.quality",
    "image.evaluate",
    "image.features",
    "image.dataset.index",
    "image.dataset.check",
    "image.dataset.records.build",
    "image.dataset.records.read",
}


def _public_functions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in caps.PUBLIC_MODULES:
        mod = importlib.import_module(name)
        names = getattr(mod, "__all__", None) or [n for n in vars(mod) if not n.startswith("_")]
        for attr in names:
            obj = getattr(mod, attr)
            if inspect.isfunction(obj) and (
                name != "aiimagekit.evaluate" or obj.__module__ == name
            ):
                out[f"{name}.{attr}"] = obj
    return out


# ---- coverage and shape -----------------------------------------------------------------


def test_every_public_function_has_an_entry_or_a_reason() -> None:
    covered = {c.call for c in caps.list_capabilities()}
    missing = sorted(
        n
        for n, f in _public_functions().items()
        if f not in covered and n not in caps.NOT_CAPABILITIES
    )
    assert missing == [], f"public functions without a capability or a reason: {missing}"
    stale = sorted(set(caps.NOT_CAPABILITIES) - set(_public_functions()))
    assert stale == []
    both = sorted(
        n for n, f in _public_functions().items() if f in covered and n in caps.NOT_CAPABILITIES
    )
    assert both == []
    assert all(len(r) > 10 for r in caps.NOT_CAPABILITIES.values())


def test_required_capabilities_are_listed() -> None:
    ids = {c.id for c in caps.list_capabilities()}
    assert ids >= REQUIRED_IDS
    assert [c.id for c in caps.list_capabilities()] == sorted(ids)
    for c in caps.list_capabilities():
        assert "__" not in c.id
        assert caps.capability_id_for_tool(caps.tool_name(c.id)) == c.id
        assert caps.get_capability(caps.tool_name(c.id)) is c


def test_unknown_id_suggests_close_ones() -> None:
    with pytest.raises(InvalidParameterError, match=r"image\.analyze"):
        caps.get_capability("image.analyse")


def test_entries_match_their_json_schema_and_the_published_file() -> None:
    on_disk = json.loads((ROOT / "docs" / "capability.schema.json").read_text("utf-8"))
    assert on_disk == CAPABILITY_JSON_SCHEMA
    listing = caps.describe_capabilities()
    assert listing["schema"] == caps.CAPABILITY_LIST_SCHEMA
    assert json.loads(json.dumps(listing, allow_nan=False)) == listing
    for d in listing["capabilities"]:
        assert set(d) == set(CAPABILITY_JSON_SCHEMA["required"])
        assert caps.validate_instance(CAPABILITY_JSON_SCHEMA, d) == [], d["id"]
        assert d["available"] is True  # no capability needs an optional group as a whole


def test_summaries_and_descriptions_come_from_the_code() -> None:
    for c in caps.list_capabilities():
        assert c.call is not None
        assert c.summary == " ".join((inspect.getdoc(c.call) or "").split("\n\n")[0].split())
        assert c.summary
        sig = inspect.signature(c.call)
        names = set(sig.parameters) - {"self"}
        assert {p.name for p in c.params if p.name != c.bound_to} | set(c.hidden) == names
        for p in c.params:
            assert p.description, (c.id, p.name)
            assert p.schema.get("description") == p.description


def test_outputs_limits_codes_and_errors() -> None:
    by_id = {c.id: c for c in caps.list_capabilities()}
    assert (by_id["image.analyze"].output_schema, by_id["image.analyze"].output_version) == (
        SCHEMA_ID,
        SCHEMA_VERSION,
    )
    assert by_id["image.dataset.index"].output_version == INDEX_VERSION
    assert by_id["image.dataset.index"].output_schema == INDEX_ID
    assert by_id["image.dataset.check"].output_schema == QA_SCHEMA_ID
    assert by_id["image.dataset.check"].output_version == QA_SCHEMA_VERSION
    for cid in ("image.dataset.records.build", "image.dataset.records.read"):
        assert by_id[cid].output_schema == RECORDS_SCHEMA_ID
        assert by_id[cid].output_version == RECORDS_SCHEMA_VERSION
    schema_files = {
        json.loads(p.read_text("utf-8"))["$id"] for p in (ROOT / "docs").glob("*.schema.json")
    }
    known = set(guidance.WORDING) | set(PROBLEM_CODES)
    for c in caps.list_capabilities():
        if c.output_schema is not None:
            assert f"{c.output_schema}/{c.output_version}" in schema_files, c.id
        else:
            assert c.output_type, c.id
        for family in c.codes:
            prefix = family.rstrip("*")
            assert any(code.startswith(prefix) for code in known), (c.id, family)
        assert set(c.errors) <= set(ERROR_CODES), c.id
        for name, defaults in c.limits.items():
            assert defaults, (c.id, name)
    assert by_id["image.dataset.index"].limits["IndexLimits"]["max_files"] == 200_000
    assert by_id["image.load"].limits["LoadLimits"]["allowed_formats"] == [
        "BMP",
        "JPEG",
        "PNG",
        "TIFF",
        "WEBP",
    ]


def test_gate_rule() -> None:
    """Gated exactly when a capability reads a whole folder or writes files; every gate has
    a reason; everything that opens images says what it does with metadata."""
    for c in caps.list_capabilities():
        risky = bool({"reads_folder", "writes_files"} & set(c.side_effects))
        assert c.gated == risky, c.id
        assert bool(c.gate_reason) == c.gated, c.id
        assert c.side_effects, c.id
        assert c.privacy, c.id
    by_id = {c.id: c for c in caps.list_capabilities()}
    assert not by_id["image.analyze"].gated
    assert by_id["image.dataset.index"].gated
    assert by_id["image.clean_copy"].gated
    assert any("never read" in t for t in by_id["image.analyze"].privacy)


def test_examples_are_valid_arguments() -> None:
    for c in caps.list_capabilities():
        assert caps.validate_arguments(c.id, c.example) == [], c.id
    assert caps.validate_arguments("image.analyze", {}) == ["arguments: missing 'source'"]
    assert caps.validate_arguments("image.analyze", {"source": "a.jpg", "config": {}}) == [
        "arguments: unknown key 'config'"
    ]
    errs = caps.validate_arguments(
        "image.dataset.index", {"root": "x", "labels": "folder", "limits": {"max_files": "9"}}
    )
    assert len(errs) == 2


def test_tool_export_formats() -> None:
    n = len(caps.available())
    plain = caps.export_tools("json_schema")
    assert len(plain) == n
    assert plain["image.analyze"]["$schema"] == caps.DIALECT
    assert plain["image.analyze"]["title"] == "image.analyze"
    listed = caps.export_tools("input_schema")
    assert {t["name"] for t in listed} == {caps.tool_name(c.id) for c in caps.available()}
    for t in listed:
        assert set(t) == {"name", "description", "input_schema"}
        assert t["input_schema"]["type"] == "object"
        assert len(t["name"]) <= 64
        assert t["name"].replace("_", "").isalnum()
    fn = caps.export_tools("function_parameters")
    assert fn[0]["type"] == "function"
    assert set(fn[0]["function"]) == {"name", "description", "parameters"}
    gated = next(t for t in listed if t["name"] == "image__dataset__index")
    assert "approval" in gated["description"]
    with pytest.raises(InvalidParameterError, match="unknown tool format"):
        caps.export_tools("xml")


def test_availability_uses_find_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    assert caps.extra_installed(None)
    assert not caps.extra_installed("no_such_group")
    monkeypatch.setitem(availability.EXTRA_PACKAGES, "fake", ("no_such_package_xyz",))
    assert availability.installed_extras()["fake"] is False
    monkeypatch.setitem(availability.EXTRA_PACKAGES, "fake", ("json",))
    assert availability.installed_extras()["fake"] is True
    real = caps.get_capability("image.dataset.records.write")
    assert real.param_extras == {"parquet": {"true": "parquet"}}
    import dataclasses

    needy = dataclasses.replace(real, extra="fake_missing")
    monkeypatch.setitem(availability.EXTRA_PACKAGES, "fake_missing", ("no_such_package_xyz",))
    assert not caps.is_available(needy)


def test_listing_does_not_import_optional_packages() -> None:
    code = (
        "import sys; from aiimagekit import capabilities as c; c.describe_capabilities(); "
        "c.export_tools('input_schema'); print('pyarrow' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_undeclared_non_json_argument_stops_the_build() -> None:
    def f(image: np.ndarray, n: int = 1) -> None:
        """Doc."""

    with pytest.raises(caps.CapabilityDeclarationError, match="no JSON form"):
        param_specs(f, {}, {}, {}, {})
    with pytest.raises(caps.CapabilityDeclarationError, match="cannot be hidden"):
        param_specs(f, {}, {"image": "x"}, {}, {})
    with pytest.raises(caps.CapabilityDeclarationError, match="does not have"):
        param_specs(f, {"other": "image"}, {}, {}, {})
    (spec_image, spec_n) = param_specs(f, {"image": "image_pixels"}, {}, {}, {})
    assert spec_image.required
    assert spec_n.schema == {"type": "integer", "default": 1}
    assert type_schema(complex) is None


# ---- calling ----------------------------------------------------------------------------


def _photo(path: Path, seed: int = 0, fmt: str = "PNG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(detailed_bgr(seed, 128)[:, :, ::-1]).save(path, format=fmt)
    return path


def test_call_single_image_capabilities(tmp_path: Path) -> None:
    photo = _photo(tmp_path / "p.png")
    ctx = caps.call("image.analyze", {"source": str(photo)})
    payload = caps.result_to_json(ctx)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert set(payload["guidance"]) == {"summary", "caveats", "next_steps"}
    q = caps.call(
        "image.quality",
        {
            "image": str(photo),
            "thresholds": {"glare": {"max_fraction": 0.5}},
            "glare_region": [0, 0, 64, 64],
        },
    )
    assert caps.result_to_json(q)["glare"]["region"] is not None
    feats = caps.call("image__features", {"image": str(photo), "families": ["color"]})
    assert all(k.startswith("feat.color.") for k in feats)
    loaded = caps.call("image.load", {"source": str(photo), "limits": {"allowed_formats": ["PNG"]}})
    assert caps.result_to_json(loaded)["source_format"] == "PNG"
    jpeg = _photo(tmp_path / "p.jpg", fmt="JPEG")
    with pytest.raises(UnsupportedFormatError):
        caps.call("image.load", {"source": str(jpeg), "limits": {"allowed_formats": ["PNG"]}})
    ev = caps.result_to_json(caps.call("image.evaluate", {"path": str(photo)}))
    assert ev["error"] is None
    assert ev["context"]["schema"] == SCHEMA_ID
    with pytest.raises(InvalidParameterError, match="unknown key"):
        caps.call("image.analyze", {"source": str(photo), "x": 1})


def test_gated_calls_need_approval_and_chain_by_step(tmp_path: Path) -> None:
    root = tmp_path / "images"
    for label in ("a", "b"):
        for k in range(3):
            _photo(root / label / f"{k}.png", seed=10 * k + (label == "b"))
    with pytest.raises(ApprovalRequiredError, match="approval"):
        caps.call("image.dataset.index", {"root": str(root)})
    assert ApprovalRequiredError.code == "capability.approval_required"
    assert ERROR_CODES["capability.approval_required"] is ApprovalRequiredError
    index = caps.call("image.dataset.index", {"root": str(root)}, approve=True)
    assert isinstance(index, DatasetIndex)
    results: dict[str, Any] = {"index": index}
    with pytest.raises(InvalidParameterError, match="no earlier result named 'qa'"):
        caps.call(
            "image.dataset.records.build",
            {"index": {"$step": "index"}, "qa": {"$step": "qa"}, "root": str(root)},
            results=results,
            approve=True,
        )
    qa = caps.call(
        "image.dataset.check",
        {"index": {"$step": "index"}, "root": str(root), "quality": False},
        results=results,
        approve=True,
    )
    assert isinstance(qa, DatasetQA)
    results["qa"] = qa
    with pytest.raises(InvalidParameterError, match="expected a DatasetQA"):
        caps.call(
            "image.dataset.records.build",
            {"index": {"$step": "index"}, "qa": {"$step": "index"}, "root": str(root)},
            results=results,
            approve=True,
        )
    records = caps.call(
        "image.dataset.records.build",
        {
            "index": {"$step": "index"},
            "qa": {"$step": "qa"},
            "root": str(root),
            "features": ["color"],
        },
        results=results,
        approve=True,
    )
    assert isinstance(records, ImageRecords)
    results["records"] = records
    out = tmp_path / "records"
    with pytest.raises(ApprovalRequiredError):
        caps.call(
            "image.dataset.records.write",
            {"records": {"$step": "records"}, "folder": str(out)},
            results=results,
        )
    assert not out.exists()
    caps.call(
        "image.dataset.records.write",
        {"records": {"$step": "records"}, "folder": str(out)},
        results=results,
        approve=True,
    )
    back = caps.call("image.dataset.records.read", {"path": str(out)})
    assert back == records
    assert caps.result_to_json(back)["schema"] == RECORDS_SCHEMA_ID


def test_tool_script_prints_json() -> None:
    for extra in ([], ["--tools", "input_schema", "--available"]):
        out = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "capabilities.py"), *extra],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(out.stdout)
        assert data


def test_parquet_value_follows_the_optional_package(tmp_path: Path) -> None:
    """``parquet=True`` needs pyarrow: reported by find_spec, refused without it."""
    has = caps.installed_extras()["parquet"]
    root = tmp_path / "images"
    for k in range(2):
        _photo(root / f"{k}.png", seed=k)
    index = caps.call("image.dataset.index", {"root": str(root)}, approve=True)
    qa = caps.call(
        "image.dataset.check",
        {"index": {"$step": "i"}, "root": str(root), "quality": False},
        results={"i": index},
        approve=True,
    )
    records = caps.call(
        "image.dataset.records.build",
        {"index": {"$step": "i"}, "qa": {"$step": "q"}, "root": str(root), "features": ["color"]},
        results={"i": index, "q": qa},
        approve=True,
    )
    args = {"records": {"$step": "r"}, "folder": str(tmp_path / "out"), "parquet": True}
    if has:
        caps.call("image.dataset.records.write", args, results={"r": records}, approve=True)
        assert (tmp_path / "out" / "records.parquet").exists()
    else:
        with pytest.raises(InvalidParameterError, match="pyarrow"):
            caps.call("image.dataset.records.write", args, results={"r": records}, approve=True)
