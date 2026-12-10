"""Guidance (I4): one wording table for every emitted code, and the ``guidance`` block of
every top-level result (VisualContext, DatasetIndex, DatasetQA, ImageRecords).

Every image is generated here.
"""

from __future__ import annotations

import dataclasses
import json
import re
import string
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import aiimagekit as aik
from aiimagekit import guidance as g
from aiimagekit.context import FINDING_CODES, JSON_SCHEMA, validate_context
from aiimagekit.dataset import (
    QA_SCHEMA_VERSION,
    RECORDS_SCHEMA_VERSION,
    SCHEMA_VERSION,
    build_records,
    check_dataset,
    index_dataset,
    read_records,
    validate_index,
    validate_qa,
    validate_records_schema,
)
from aiimagekit.dataset.qa_model import LIMIT_CODES, QUALITY_CHECKS

from .synth import detailed_bgr

PKG = Path(aik.__file__).resolve().parent

#: Literal codes passed to the helpers that turn a code into words.
_LITERAL = re.compile(
    r"""(?:Finding\(\s*|_caveat\(\s*|next_step_text\(\s*)"([a-z_]+\.[a-z_.]+)\""""
)


def _source() -> str:
    return "\n".join(p.read_text("utf-8") for p in sorted(PKG.rglob("*.py")))


def _emitted_caveat_codes() -> set[str]:
    """Every caveat code the dataset modules can emit: literal ones plus the two dynamic
    families (``qa.<limit>`` and ``qa.<check>_differs_by_label``)."""
    text = "\n".join(
        (PKG / "dataset" / n).read_text("utf-8") for n in ("model.py", "qa_model.py", "records.py")
    )
    codes = set(re.findall(r'_caveat\(\s*"([a-z_.]+)"', text))
    codes |= {f"qa.{c}" for c in LIMIT_CODES}
    codes |= {f"qa.{c}_differs_by_label" for c in QUALITY_CHECKS}
    return codes


def _emitted_finding_codes() -> set[str]:
    text = _source()
    codes = set(re.findall(r'Finding\(\s*"([a-z_.]+)"', text))
    codes |= set(re.findall(r'\(\s*"(quality\.[a-z_]+)",\s*"', text))  # EXPOSURE_FINDINGS
    return codes


# ---- the table --------------------------------------------------------------------------


def test_every_emitted_code_has_wording() -> None:
    findings = _emitted_finding_codes()
    caveats = _emitted_caveat_codes()
    assert len(findings) >= 18
    assert len(caveats) >= 45
    missing = sorted(c for c in findings | caveats if c not in g.WORDING)
    assert missing == [], f"codes without wording: {missing}"
    assert {c for c in findings if g.WORDING[c].kind != "finding"} == set()
    assert {c for c in caveats if g.WORDING[c].kind != "caveat"} == set()


def test_no_orphan_wording() -> None:
    """Every finding / caveat entry is emitted somewhere, every advice is used."""
    assert set(g.codes_of_kind("finding")) == _emitted_finding_codes()
    assert set(g.codes_of_kind("caveat")) == _emitted_caveat_codes()
    text = _source()
    for code in g.codes_of_kind("advice"):
        assert f'"{code}"' in text.replace(f'"{code}": _a(', ""), code
    assert set(g.codes_of_kind("summary")) == {
        "visual_context.summary",
        "dataset.summary",
        "qa.summary",
        "records.summary",
    }


def test_every_literal_code_in_the_package_is_known() -> None:
    """Codes passed literally to Finding / _caveat / next_step_text all have an entry."""
    text = _source().replace(Path(g.__file__).read_text("utf-8"), "")
    used = {m for m in _LITERAL.findall(text) if m.split(".")[0] in _FAMILIES}
    assert used, "the scan found nothing"
    assert sorted(used - set(g.WORDING)) == []


_FAMILIES = {"quality", "geometry", "color", "input", "dataset", "qa", "records", "visual_context"}


def test_entries_are_complete_and_plain() -> None:
    overclaims = re.compile(
        r"\b(guarantee[sd]?|always correct|perfect(ly)?|certified|proves?|100 ?%|never wrong)\b",
        re.IGNORECASE,
    )
    for code, w in g.WORDING.items():
        assert w.kind in g.KINDS, code
        assert code.split(".")[0] in _FAMILIES, code
        assert w.meaning, code
        assert w.meaning.strip() == w.meaning, code
        if w.kind in ("finding", "caveat", "summary"):
            assert w.text, code
        if w.kind == "advice":
            assert w.text is None, code
            assert w.next_step, code
        for t in (w.text, w.next_step, *w.parts.values()):
            if t is None:
                continue
            assert t.strip() == t or t.startswith(" "), code
            assert not overclaims.search(t), (code, t)
            # every template is a valid format string
            list(string.Formatter().parse(t))
        if w.text and w.kind != "summary":
            assert w.text.endswith((".", ")")), code


def test_finding_codes_come_from_the_table() -> None:
    assert {c: g.WORDING[c].meaning for c in g.codes_of_kind("finding")} == FINDING_CODES
    assert set(JSON_SCHEMA["properties"]["findings"]["items"]["properties"]["code"]["enum"]) == set(
        FINDING_CODES
    )
    assert {c: g.meaning(f"qa.{c}") for c in LIMIT_CODES} == LIMIT_CODES


def test_missing_code_fails_loudly() -> None:
    with pytest.raises(KeyError, match="no wording"):
        g.caveat_text("dataset.no_such_code")
    with pytest.raises(KeyError, match="no wording"):
        g.next_step_text("qa.no_such_code")
    with pytest.raises(KeyError, match="not a caveat"):
        g.caveat_text("qa.advice.group_id")


def test_caveat_text_fills_values_and_parts() -> None:
    assert g.caveat_text("records.few_groups", count=3).startswith("Only 3 group(s)")
    plain = g.caveat_text("records.quality_features", count=2)
    extra = g.caveat_text("records.quality_features", "missing", count=2)
    assert extra.startswith(plain)
    assert extra.endswith("2 row(s) have empty quality features (not measured).")
    # values are inserted as they are: braces in a label do not break the template
    assert "{x}" in g.caveat_text("dataset.single_label", label="{x}")


# ---- the block --------------------------------------------------------------------------


def test_guidance_shape_matches_the_sister_library() -> None:
    assert [f.name for f in dataclasses.fields(g.Guidance)] == ["summary", "caveats", "next_steps"]
    block = g.build_guidance("s", ["a", None, "a", "b", ""], [None, "x", "x"])
    assert block == g.Guidance("s", ("a", "b"), ("x",))
    assert block.to_dict() == {"summary": "s", "caveats": ["a", "b"], "next_steps": ["x"]}
    assert g.validate_guidance(block.to_dict()) == []
    assert g.validate_guidance({"summary": 1, "caveats": "a", "next_steps": []}) == [
        "guidance.summary: not a string",
        "guidance.caveats: not a list of strings",
    ]
    assert g.validate_guidance({"summary": "", "caveats": [], "next_steps": [], "x": 1}) == [
        "guidance: unknown key 'x'"
    ]
    assert g.validate_guidance([]) == ["guidance: not an object"]


def test_visual_context_guidance_for_a_clean_image() -> None:
    ctx = aik.analyze(detailed_bgr(0))
    d = json.loads(ctx.to_json())
    assert d["schema_version"] == "1.6.0"
    assert d["guidance"] == ctx.guidance().to_dict()
    assert d["guidance"]["summary"] == "Verdict pass: 0 error, 0 warning and 0 info finding(s)."
    assert d["guidance"]["caveats"] == []
    assert d["guidance"]["next_steps"] == []
    assert validate_context(d) == []
    old = dict(d)
    del old["guidance"]  # a 1.5 payload (no guidance) still validates
    assert validate_context(old) == []
    assert validate_context(dict(d, guidance={"summary": "x"})) != []


def test_visual_context_guidance_follows_the_findings() -> None:
    blurred = cv2.GaussianBlur(detailed_bgr(1), (0, 0), 6)
    ctx = aik.analyze(blurred)
    block = ctx.guidance()
    codes = [f.code for f in ctx.findings]
    assert "quality.blur" in codes
    assert block.summary.startswith("Verdict fail: 1 error")
    assert any(c.startswith("Image quality: blurred (score ") for c in block.caveats)
    assert g.next_step_text("quality.blur") in block.next_steps
    assert len(block.caveats) == len({f.message for f in ctx.findings})


def test_flat_image_gets_the_not_measured_advice() -> None:
    flat = np.full((200, 200, 3), 128, np.uint8)
    ctx = aik.analyze(flat)
    assert ctx.verdict is aik.Verdict.NOT_MEASURED
    assert g.next_step_text("visual_context.advice.not_measured") in ctx.guidance().next_steps


def test_identifying_metadata_step(tmp_path: Path) -> None:
    img = Image.fromarray(detailed_bgr(2)[:, :, ::-1])
    path = tmp_path / "m.jpg"
    img.save(path, comment=b"a comment")
    block = aik.analyze(path).guidance()
    assert g.next_step_text("input.identifying_metadata") in block.next_steps


# ---- dataset results --------------------------------------------------------------------


def _tree(root: Path) -> None:
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for label in ("a", "b"):
            for k in range(3):
                arr = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
                arr = cv2.GaussianBlur(arr, (0, 0), 2)
                p = root / split / label / f"{k}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(p)
    (root / "val" / "a" / "copy.png").write_bytes((root / "train" / "a" / "0.png").read_bytes())
    (root / "train" / "b" / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really")


def test_dataset_results_carry_guidance(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _tree(root)
    index = index_dataset(root)
    qa = check_dataset(index, root, quality=False)
    records = build_records(index, qa, features=("color",), root=root)
    for result, family in ((index, "dataset"), (qa, "qa"), (records, "records")):
        block = result.guidance()
        assert block.caveats == tuple(c.message for c in result.caveats())
        assert block.next_steps == result.next_steps()
        assert block.caveats, family
        assert all(c.code.startswith(family + ".") for c in result.caveats())
        assert len(set(block.next_steps)) == len(block.next_steps)
    assert "dataset.duplicates_across_splits" in {c.code for c in index.caveats()}
    assert "qa.split_leakage" in {c.code for c in qa.caveats()}

    d_index = json.loads(index.to_json())
    assert d_index["schema_version"] == SCHEMA_VERSION == "1.1.0"
    assert d_index["guidance"] == index.guidance().to_dict()
    assert d_index["guidance"]["summary"].startswith("14 image file(s) indexed")
    assert validate_index(d_index) == []
    d_qa = json.loads(qa.to_json())
    assert d_qa["schema_version"] == QA_SCHEMA_VERSION == "1.1.0"
    assert d_qa["guidance"] == qa.guidance().to_dict()
    assert validate_qa(d_qa) == []
    for payload, check in ((d_index, validate_index), (d_qa, validate_qa)):
        old = dict(payload)
        del old["guidance"]
        assert check(old) == []
        assert check(dict(payload, guidance=[])) == ["guidance: not an object"]

    out = tmp_path / "rec"
    records.write(out)
    meta = json.loads((out / "schema.json").read_text("utf-8"))
    assert meta["schema_version"] == RECORDS_SCHEMA_VERSION == "1.1.0"
    assert meta["guidance"] == records.guidance().to_dict()
    assert validate_records_schema(meta) == []
    assert read_records(out).guidance() == records.guidance()
    old = dict(meta)
    del old["guidance"]
    assert validate_records_schema(old) == []
