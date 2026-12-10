"""Dataset index (I1): layouts, manifests, safety, problems, determinism, serialisation.

Every image is generated here (tiny numpy arrays saved with Pillow) in a temp folder.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aiimagekit import InvalidParameterError, LoadLimits
from aiimagekit.dataset import (
    JSON_SCHEMA,
    PROBLEM_CODES,
    RECORD_FIELDS,
    SCHEMA_ID,
    DatasetIndex,
    ImageRecord,
    IndexLimits,
    index_dataset,
    validate_index,
)

ROOT = Path(__file__).resolve().parent.parent
_SEED = itertools.count(1)


def img(path: Path, size: tuple[int, int] = (10, 8), fmt: str = "PNG", mode: str = "RGB") -> Path:
    """A small image with unique random content (no accidental duplicates)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(next(_SEED))
    w, h = size
    arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).convert(mode).save(path, format=fmt)
    return path


def codes(index: DatasetIndex) -> list[str]:
    return [p.code for p in index.problems]


def by_path(index: DatasetIndex) -> dict[str, ImageRecord]:
    return {r.relpath: r for r in index.records}


def can_symlink(tmp: Path) -> bool:
    try:
        os.symlink(tmp, tmp / "_probe_link")
    except (OSError, NotImplementedError):
        return False
    (tmp / "_probe_link").unlink()
    return True


# ---- layouts -----------------------------------------------------------------------------


def test_class_folders(tmp_path: Path) -> None:
    for label in ("cat", "dog"):
        for i in range(3):
            img(tmp_path / label / f"{i}.png")
    img(tmp_path / "dog" / "sub" / "deep.png")  # nested: label is the first folder
    idx = index_dataset(tmp_path)
    assert idx.layout == "class_folders"
    assert idx.label_source == "folders"
    assert idx.split_source == "none"
    assert idx.counts_by_label() == {"cat": 3, "dog": 4}
    assert by_path(idx)["dog/sub/deep.png"].label == "dog"
    assert any("labels from folder names" in r for r in idx.layout_reasons)
    rec = idx.records[0]
    assert rec.status == "ok"
    assert rec.format == "PNG"
    assert (rec.width, rec.height, rec.mode, rec.channels) == (10, 8, "RGB", 3)
    assert rec.image_id is not None
    assert len(rec.image_id) == 64
    assert rec.bytes == (tmp_path / rec.relpath).stat().st_size


def test_image_id_is_sha256_of_bytes(tmp_path: Path) -> None:
    import hashlib

    p = img(tmp_path / "a.png")
    idx = index_dataset(tmp_path)
    assert idx.records[0].image_id == hashlib.sha256(p.read_bytes()).hexdigest()


def test_split_class_folders_with_aliases(tmp_path: Path) -> None:
    for split in ("train", "valid", "TEST"):
        for label in ("a", "b"):
            img(tmp_path / split / label / "x.png")
    img(tmp_path / "train" / "loose.png")  # in a split but not in a label folder
    idx = index_dataset(tmp_path)
    assert idx.layout == "split_class_folders"
    assert idx.split_source == "folders"
    assert idx.label_source == "folders"
    assert idx.counts_by_split() == {"test": 2, "train": 3, "val": 2}
    assert idx.counts_by_label() == {"a": 3, "b": 3}
    assert by_path(idx)["train/loose.png"].label is None
    assert "file.unlabelled" in codes(idx)
    assert any(c.code == "dataset.unlabelled" for c in idx.caveats())


def test_split_folders_without_labels(tmp_path: Path) -> None:
    for split in ("train", "val", "test"):
        img(tmp_path / split / "x.png")
    idx = index_dataset(tmp_path)
    assert idx.layout == "split_folders"
    assert idx.label_source == "none"
    assert idx.counts_by_split() == {"test": 1, "train": 1, "val": 1}
    assert "file.unlabelled" not in codes(idx)


def test_flat(tmp_path: Path) -> None:
    for i in range(3):
        img(tmp_path / f"{i}.png")
    idx = index_dataset(tmp_path)
    assert idx.layout == "flat"
    assert idx.label_source == "none"
    assert [r.relpath for r in idx.records] == ["0.png", "1.png", "2.png"]
    assert all(r.label is None and r.split is None for r in idx.records)


def test_mixed_split_and_class_names_read_as_labels(tmp_path: Path) -> None:
    img(tmp_path / "train" / "x.png")
    img(tmp_path / "cat" / "y.png")
    idx = index_dataset(tmp_path)
    assert idx.layout == "class_folders"
    assert idx.counts_by_label() == {"cat": 1, "train": 1}
    assert any("mix split names" in r for r in idx.layout_reasons)


def test_forced_modes(tmp_path: Path) -> None:
    for split in ("train", "test"):
        img(tmp_path / split / "a" / "x.png")
    none = index_dataset(tmp_path, labels="none", splits="none")
    assert none.layout == "flat"
    assert none.counts_by_label() == {}
    no_split = index_dataset(tmp_path, splits="none")
    assert no_split.layout == "class_folders"
    assert no_split.counts_by_label() == {"test": 1, "train": 1}
    forced = index_dataset(tmp_path, labels="folders", splits="folders")
    assert forced.layout == "split_class_folders"


def test_forced_split_folders_without_any(tmp_path: Path) -> None:
    img(tmp_path / "cat" / "x.png")
    with pytest.raises(InvalidParameterError, match="splits='folders'"):
        index_dataset(tmp_path, splits="folders")


def test_bad_arguments(tmp_path: Path) -> None:
    img(tmp_path / "x.png")
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, labels="manifest")
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, labels="bogus")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, splits="bogus")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path / "x.png")  # not a folder
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path / "missing")
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, extensions=[])
    with pytest.raises(InvalidParameterError):
        IndexLimits(max_files=0)
    m = tmp_path / "m.csv"
    m.write_text("path\nx.png\n", encoding="utf-8")
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, manifest=m, labels="folders")
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, manifest=m, splits="folders")


def test_stray_manifest_is_mentioned(tmp_path: Path) -> None:
    img(tmp_path / "x.png")
    (tmp_path / "labels.csv").write_text("path,label\nx.png,a\n", encoding="utf-8")
    idx = index_dataset(tmp_path)
    assert any("labels.csv" in r and "manifest=" in r for r in idx.layout_reasons)


# ---- manifests ---------------------------------------------------------------------------


def test_manifest_csv(tmp_path: Path) -> None:
    root = tmp_path / "root"
    for name in ("a.png", "b.png", "sub/c.png", "unlisted.png"):
        img(root / name)
    img(tmp_path / "outside.png")
    rows = [
        ["path", "label", "split", "group"],
        ["a.png", "cat", "train", "g1"],
        ["sub\\c.png", " dog ", "Validation", "g1"],
        ["b.png", "", "holdout", ""],
        ["missing.png", "cat", "train", ""],
        ["../outside.png", "cat", "train", ""],
        [str(tmp_path / "outside.png"), "cat", "train", ""],
        ["./a.png", "cat", "train", ""],
        ["", "cat", "train", ""],
    ]
    m = tmp_path / "manifest.csv"
    with m.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    idx = index_dataset(root, manifest=m)
    assert idx.layout == "manifest"
    assert idx.label_source == "manifest"
    assert idx.split_source == "manifest"
    recs = by_path(idx)
    assert sorted(recs) == ["a.png", "b.png", "sub/c.png"]
    c = recs["sub/c.png"]
    assert (c.label, c.split, c.group) == ("dog", "val", "g1")
    b = recs["b.png"]
    assert (b.label, b.split) == (None, "holdout")
    found = codes(idx)
    assert found.count("manifest.outside_root") == 2
    assert "manifest.missing_file" in found
    assert "manifest.duplicate_path" in found
    assert "manifest.bad_row" in found
    assert "manifest.unknown_split" in found
    assert "file.unlabelled" in found
    unlisted = [p.relpath for p in idx.problems if p.code == "manifest.unlisted_file"]
    assert unlisted == ["unlisted.png"]
    assert idx.settings["manifest"] == "manifest.csv"  # name only, never the full path


def test_manifest_jsonl(tmp_path: Path) -> None:
    img(tmp_path / "a.png")
    img(tmp_path / "b.png")
    m = tmp_path / "m.jsonl"
    m.write_text(
        "\n".join(
            [
                json.dumps({"path": "a.png", "label": 1}),
                json.dumps({"path": "b.png", "label": None, "split": "test"}),
                "{not json",
                json.dumps(["a list"]),
                json.dumps({"path": "a.png", "label": {"nested": 1}}),
                "",
            ]
        ),
        encoding="utf-8",
    )
    idx = index_dataset(tmp_path, manifest=m)
    recs = by_path(idx)
    assert recs["a.png"].label == "1"
    assert recs["b.png"].split == "test"
    assert codes(idx).count("manifest.bad_row") == 3
    assert "manifest.unlisted_file" not in codes(idx)  # m.jsonl is not an image


def test_manifest_without_label_column_and_split_ignored(tmp_path: Path) -> None:
    img(tmp_path / "a.png")
    m = tmp_path / "m.csv"
    m.write_text("path,split\na.png,train\n", encoding="utf-8")
    idx = index_dataset(tmp_path, manifest=m, splits="none")
    assert idx.label_source == "none"
    assert idx.split_source == "none"
    assert idx.records[0].split is None
    assert "file.unlabelled" not in codes(idx)


def test_unusable_manifests_raise(tmp_path: Path) -> None:
    img(tmp_path / "a.png")
    no_path = tmp_path / "m.csv"
    no_path.write_text("file,label\na.png,x\n", encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="path"):
        index_dataset(tmp_path, manifest=no_path)
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, manifest=tmp_path / "absent.csv")
    txt = tmp_path / "m.txt"
    txt.write_text("path\na.png\n", encoding="utf-8")
    with pytest.raises(InvalidParameterError):
        index_dataset(tmp_path, manifest=txt)
    latin = tmp_path / "latin.csv"
    latin.write_bytes(b"path,label\na.png,caf\xe9\n")
    with pytest.raises(InvalidParameterError, match="UTF-8"):
        index_dataset(tmp_path, manifest=latin)
    big = tmp_path / "big.csv"
    big.write_text("path\n" + "a.png\n" * 50, encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="max_manifest_bytes"):
        index_dataset(tmp_path, manifest=big, limits=IndexLimits(max_manifest_bytes=64))


def test_manifest_row_limit(tmp_path: Path) -> None:
    for i in range(4):
        img(tmp_path / f"{i}.png")
    m = tmp_path / "m.csv"
    m.write_text("path\n" + "".join(f"{i}.png\n" for i in range(4)), encoding="utf-8")
    idx = index_dataset(tmp_path, manifest=m, limits=IndexLimits(max_manifest_rows=2))
    assert len(idx.records) == 2
    assert idx.truncated
    assert "manifest.max_rows" in codes(idx)


# ---- safety ------------------------------------------------------------------------------


def test_symlink_escape_refused(tmp_path: Path) -> None:
    if not can_symlink(tmp_path):
        pytest.skip("symbolic links not available")
    root = tmp_path / "root"
    img(root / "cat" / "in.png")
    secret = tmp_path / "secret"
    img(secret / "s.png")
    os.symlink(secret, root / "linked_dir", target_is_directory=True)
    os.symlink(secret / "s.png", root / "cat" / "linked.png")
    os.symlink(root / "cat" / "in.png", root / "cat" / "inside_link.png")
    default = index_dataset(root)
    assert [r.relpath for r in default.records] == ["cat/in.png"]
    assert codes(default).count("walk.symlink_skipped") == 3
    assert default.walk.symlinks_skipped == 3
    followed = index_dataset(root, follow_symlinks=True)
    paths = [r.relpath for r in followed.records]
    assert paths == ["cat/in.png", "cat/inside_link.png"]  # only the link inside the root
    assert codes(followed).count("walk.symlink_outside_root") == 2
    # Manifest entries cannot reach outside through a link either.
    m = tmp_path / "m.csv"
    m.write_text("path,label\nlinked_dir/s.png,x\ncat/inside_link.png,x\n", encoding="utf-8")
    via = index_dataset(root, manifest=m)
    assert {(p.relpath, p.code) for p in via.problems} >= {
        ("cat/inside_link.png", "manifest.symlink_skipped"),
        ("linked_dir/s.png", "manifest.outside_root"),
    }
    assert via.records == ()


def test_symlink_loop_is_not_followed_twice(tmp_path: Path) -> None:
    if not can_symlink(tmp_path):
        pytest.skip("symbolic links not available")
    img(tmp_path / "a" / "x.png")
    os.symlink(tmp_path / "a", tmp_path / "a" / "loop", target_is_directory=True)
    idx = index_dataset(tmp_path, follow_symlinks=True)
    assert [r.relpath for r in idx.records] == ["a/x.png"]
    assert "walk.symlink_loop" in codes(idx)


def test_hidden_entries_skipped(tmp_path: Path) -> None:
    img(tmp_path / "cat" / "x.png")
    img(tmp_path / "cat" / ".hidden.png")
    img(tmp_path / ".cache" / "y.png")
    img(tmp_path / "__MACOSX" / "cat" / "z.png")
    (tmp_path / "cat" / "notes.txt").write_text("not an image", encoding="utf-8")
    idx = index_dataset(tmp_path)
    assert [r.relpath for r in idx.records] == ["cat/x.png"]
    assert idx.walk.hidden_skipped == 3
    assert idx.walk.other_files == 1
    assert idx.problems == ()


def test_problem_files_reported_not_raised(tmp_path: Path) -> None:
    img(tmp_path / "good.png")
    (tmp_path / "garbage.png").write_bytes(b"this is not an image at all")
    (tmp_path / "empty.jpg").write_bytes(b"")
    png = img(tmp_path / "tmp.png").read_bytes()
    (tmp_path / "tmp.png").unlink()
    (tmp_path / "broken.png").write_bytes(png[:8] + b"\x00" * 30)  # signature, bad IHDR
    img(tmp_path / "actually_png.jpg")  # PNG bytes behind a .jpg extension
    img(tmp_path / "anim.gif", fmt="GIF")
    idx = index_dataset(tmp_path)
    status = {r.relpath: r.status for r in idx.records}
    assert status == {
        "actually_png.jpg": "ok",
        "anim.gif": "unsupported_format",
        "broken.png": "bad_header",
        "empty.jpg": "empty",
        "garbage.png": "unrecognised",
        "good.png": "ok",
    }
    by_code = {(p.relpath, p.code) for p in idx.problems}
    assert ("actually_png.jpg", "file.extension_mismatch") in by_code
    assert ("empty.jpg", "file.empty") in by_code
    assert ("garbage.png", "file.unrecognised") in by_code
    assert ("broken.png", "file.bad_header") in by_code
    assert ("anim.gif", "file.unsupported_format") in by_code
    assert by_path(idx)["empty.jpg"].image_id is None
    assert by_path(idx)["garbage.png"].image_id is not None
    assert any(c.code == "dataset.problem_files" for c in idx.caveats())


def test_load_limits_reused(tmp_path: Path) -> None:
    img(tmp_path / "wide.png", size=(40, 4))
    img(tmp_path / "small.png", size=(4, 4))
    idx = index_dataset(tmp_path, load_limits=LoadLimits(max_width=20))
    wide = by_path(idx)["wide.png"]
    assert wide.status == "too_large"
    assert wide.width == 40
    by_bytes = index_dataset(tmp_path, load_limits=LoadLimits(max_bytes=50))
    assert {r.status for r in by_bytes.records} == {"too_large"}
    assert all(r.image_id is None for r in by_bytes.records)
    png_only = index_dataset(tmp_path, load_limits=LoadLimits(allowed_formats=frozenset({"JPEG"})))
    assert {r.status for r in png_only.records} == {"unsupported_format"}


def test_decompression_bomb_header(tmp_path: Path) -> None:
    # A real PNG header declaring 100 000 x 100 000 pixels; only the header is read.
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", 100_000, 100_000, 8, 0, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")
    (tmp_path / "bomb.png").write_bytes(data)
    idx = index_dataset(tmp_path)
    assert idx.records[0].status == "too_large"
    assert "file.too_large" in codes(idx)


def test_read_headers_off(tmp_path: Path) -> None:
    img(tmp_path / "a.png")
    idx = index_dataset(tmp_path, read_headers=False)
    rec = idx.records[0]
    assert rec.status == "ok"
    assert rec.format == "PNG"
    assert rec.width is None
    assert rec.mode is None


def test_extensions_argument(tmp_path: Path) -> None:
    img(tmp_path / "a.png")
    img(tmp_path / "b.bmp", fmt="BMP")
    idx = index_dataset(tmp_path, extensions=["BMP"])
    assert [r.relpath for r in idx.records] == ["b.bmp"]
    assert idx.walk.other_files == 1


def test_file_count_limit(tmp_path: Path) -> None:
    for i in range(8):
        img(tmp_path / f"{i}.png")
    idx = index_dataset(tmp_path, limits=IndexLimits(max_files=5))
    assert len(idx.records) == 5
    assert idx.truncated
    assert "walk.max_files" in codes(idx)
    assert idx.caveats()[0].code == "dataset.truncated"
    assert "INCOMPLETE" in idx.summary()


def test_entry_and_depth_limits(tmp_path: Path) -> None:
    for i in range(6):
        (tmp_path / f"{i}.txt").write_text("x", encoding="utf-8")
    entries = index_dataset(tmp_path, limits=IndexLimits(max_entries=3))
    assert entries.truncated
    assert "walk.max_entries" in codes(entries)
    img(tmp_path / "a" / "b" / "c" / "deep.png")
    img(tmp_path / "a" / "top.png")
    deep = index_dataset(tmp_path, limits=IndexLimits(max_depth=2))
    assert [r.relpath for r in deep.records] == ["a/top.png"]
    assert "walk.too_deep" in codes(deep)


# ---- Unicode -----------------------------------------------------------------------------


def test_arabic_folder_and_label_names(tmp_path: Path) -> None:
    img(tmp_path / "قطط" / "صورة ١.png")
    img(tmp_path / "كلاب" / "صورة ٢.png")
    nfd = unicodedata.normalize("NFD", "أسود")  # alef with hamza above, decomposed
    img(tmp_path / nfd / "x.png")
    idx = index_dataset(tmp_path)
    assert idx.layout == "class_folders"
    assert set(idx.counts_by_label()) == {"قطط", "كلاب", "أسود"}  # labels in NFC
    assert "قطط/صورة ١.png" in by_path(idx)
    out = tmp_path / "index.jsonl"
    idx.to_jsonl(out)
    assert "قطط" in out.read_text(encoding="utf-8")  # stored as text, not \\u escapes
    assert DatasetIndex.from_jsonl(out) == idx


def test_arabic_manifest(tmp_path: Path) -> None:
    img(tmp_path / "صور" / "١.png")
    m = tmp_path / "قائمة.csv"
    m.write_text("﻿path,label\nصور/١.png,قطة\n", encoding="utf-8")  # with a BOM
    idx = index_dataset(tmp_path, manifest=m)
    assert idx.records[0].label == "قطة"


# ---- determinism and serialisation -------------------------------------------------------


def _mixed_tree(root: Path) -> None:
    for split in ("train", "val"):
        for label in ("b", "a"):
            for i in range(2):
                img(root / split / label / f"{i}.png")
    (root / "train" / "a" / "bad.png").write_bytes(b"nope")


def test_deterministic(tmp_path: Path) -> None:
    _mixed_tree(tmp_path)
    first, second = index_dataset(tmp_path), index_dataset(tmp_path)
    assert first.to_json() == second.to_json()
    assert first.summary() == second.summary()
    paths = [r.relpath for r in first.records]
    assert paths == sorted(paths)
    out, out2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.to_jsonl(out)
    second.to_jsonl(out2)
    assert out.read_bytes() == out2.read_bytes()
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text  # no absolute paths stored
    assert tmp_path.name not in text


def test_jsonl_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _mixed_tree(root)
    idx = index_dataset(root)
    out = tmp_path / "index.jsonl"
    idx.to_jsonl(out)
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "header"
    assert lines[0]["schema"] == SCHEMA_ID
    assert sum(1 for x in lines if x["type"] == "record") == len(idx.records)
    back = DatasetIndex.from_jsonl(out)
    assert back == idx
    assert back.to_dict() == idx.to_dict()
    assert back.settings == idx.settings


def test_from_jsonl_rejects_bad_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"type": "record", "relpath": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="header"):
        DatasetIndex.from_jsonl(bad)
    img(tmp_path / "d" / "a.png")
    good = index_dataset(tmp_path / "d").to_dict()
    good["schema_version"] = "2.0.0"
    with pytest.raises(InvalidParameterError, match="schema_version"):
        DatasetIndex.from_dict(good)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(InvalidParameterError):
        DatasetIndex.from_jsonl(empty)


def test_csv_export(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _mixed_tree(root)
    idx = index_dataset(root)
    out = tmp_path / "index.csv"
    idx.to_csv(out)
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == RECORD_FIELDS
    assert len(rows) == len(idx.records)
    bad = next(r for r in rows if r["relpath"] == "train/a/bad.png")
    assert bad["status"] == "unrecognised"
    assert bad["width"] == ""


def test_to_records_and_schema(tmp_path: Path) -> None:
    _mixed_tree(tmp_path)
    idx = index_dataset(tmp_path)
    records = idx.to_records()
    assert [tuple(r) for r in records] == [RECORD_FIELDS] * len(records)
    payload = json.loads(idx.to_json())
    assert validate_index(payload) == []
    assert payload["counts"]["by_label"] == {"a": 4, "b": 4}
    broken = dict(payload, layout="spiral")
    assert validate_index(broken) != []
    on_disk = json.loads((ROOT / "docs" / "dataset_index.schema.json").read_text("utf-8"))
    assert on_disk == JSON_SCHEMA
    assert set(JSON_SCHEMA["properties"]["problems"]["items"]["properties"]["code"]["enum"]) == set(
        PROBLEM_CODES
    )


# ---- caveats and summary -----------------------------------------------------------------


def test_caveats(tmp_path: Path) -> None:
    same = img(tmp_path / "train" / "a" / "x.png").read_bytes()
    (tmp_path / "test" / "b").mkdir(parents=True)
    (tmp_path / "test" / "b" / "copy.png").write_bytes(same)  # same bytes, other split + label
    for i in range(12):
        img(tmp_path / "train" / "big cat" / f"{i}.png")
    img(tmp_path / "train" / "big  cat" / "0.png")  # differs only in spaces
    img(tmp_path / "train" / "a" / "gray.jpg", fmt="JPEG", mode="L")
    idx = index_dataset(tmp_path)
    found = {c.code for c in idx.caveats()}
    assert {
        "dataset.duplicate_files",
        "dataset.duplicates_across_splits",
        "dataset.duplicates_across_labels",
        "dataset.few_images_per_label",
        "dataset.label_imbalance",
        "dataset.mixed_formats",
        "dataset.mixed_modes",
        "dataset.similar_labels",
    } <= found
    assert list(idx.duplicates().values()) == [("test/b/copy.png", "train/a/x.png")]
    text = idx.summary()
    assert "Layout: split_class_folders" in text
    assert "Next steps:" in text
    assert "check_dataset(index, root)" in text


def test_single_label_and_empty(tmp_path: Path) -> None:
    img(tmp_path / "images" / "x.png")
    idx = index_dataset(tmp_path)
    assert "dataset.single_label" in {c.code for c in idx.caveats()}
    empty = tmp_path / "empty"
    empty.mkdir()
    none = index_dataset(empty)
    assert none.records == ()
    assert none.caveats()[0].code == "dataset.empty"
    assert "0 image file(s)" in none.summary()


# ---- packaging ---------------------------------------------------------------------------


def test_import_aiimagekit_does_not_load_the_dataset_package() -> None:
    code = "import sys, aiimagekit; print('aiimagekit.dataset' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert out.stdout.strip() == "False"


def test_csv_export_escapes_formula_like_text(tmp_path: Path) -> None:
    root = tmp_path / "data"
    names = ["=SUM(A1).png", "+1.png", "-x.png", "@a.png", "'q.png", "ok.png"]
    for name in names:
        img(root / "=label" / name)
    idx = index_dataset(root)
    out = tmp_path / "index.csv"
    idx.to_csv(out)
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rel = {r["relpath"] for r in rows}
    assert rel == {"'=label/" + n for n in names}  # the folder makes every path start with =
    assert {r["label"] for r in rows} == {"'=label"}
    assert all(r["bytes"].isdigit() for r in rows)  # numbers are not escaped
    flat = tmp_path / "flat"
    for name in names:
        img(flat / name)
    idx = index_dataset(flat)
    idx.to_csv(out)
    with out.open(encoding="utf-8", newline="") as fh:
        rel = {r["relpath"] for r in csv.DictReader(fh)}
    assert rel == {"'=SUM(A1).png", "'+1.png", "'-x.png", "'@a.png", "''q.png", "ok.png"}
    assert {r.relpath for r in idx.records} == set(names)  # the index itself is unchanged
