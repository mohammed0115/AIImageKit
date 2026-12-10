"""Image records (I3): build_records joins index + QA + features, column roles, the sidecar
contract, CSV safety, determinism, limits, and an end-to-end training check that reads the
files the way a downstream tabular library would (no import of any such library).

Every image is generated here (coloured stripe patterns saved with Pillow).
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aiimagekit import InvalidParameterError, LoadLimits
from aiimagekit.dataset import (
    DTYPES,
    RECORDS_SCHEMA_ID,
    RECORDS_SIDECAR_SCHEMA,
    ROLES,
    FeatureCollector,
    ImageRecords,
    QALimits,
    build_records,
    check_dataset,
    index_dataset,
    read_records,
    validate_records_schema,
)
from aiimagekit.features import DEFAULT_FAMILIES, feature_names

ROOT = Path(__file__).resolve().parent.parent
N_DEFAULT = len(feature_names(DEFAULT_FAMILIES))
NEVER_FEATURES = {
    "image_id",
    "relpath",
    "label",
    "split",
    "group_id",
    "cluster_id",
    "status",
    "phash",
    "leak",
    "label_conflict",
}


def pattern(rng: np.random.Generator, kind: str, size: tuple[int, int] | None = None) -> np.ndarray:
    """RGB stripes with random colours, period, phase and size: ``h`` horizontal, ``v``
    vertical. The class is the orientation; colours carry no class information."""
    w, h = size or (int(rng.integers(64, 160)), int(rng.integers(64, 160)))
    y, x = np.mgrid[0:h, 0:w]
    freq = rng.uniform(0.2, 0.6)
    t = np.sin((y if kind == "h" else x) * freq + rng.uniform(0, 6.3))
    t += rng.normal(0, 0.3, t.shape)
    c1, c2 = rng.integers(140, 256, 3), rng.integers(0, 100, 3)  # light and dark, any hue
    if rng.integers(0, 2):
        c1, c2 = c2, c1
    out = np.where(t[..., None] > 0, c1, c2).astype(np.uint8)
    return out


def save(path: Path, rgb: np.ndarray, fmt: str = "PNG", **kw: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format=fmt, **kw)
    return path


def two_class_tree(root: Path, per_class: int = 20, seed: int = 0) -> None:
    """Class folders ``h``/``v``; every base image also has a JPEG copy (a near-duplicate
    that must stay in the same fold)."""
    rng = np.random.default_rng(seed)
    for kind in ("h", "v"):
        for i in range(per_class):
            rgb = pattern(rng, kind)
            save(root / kind / f"{i:02d}.png", rgb)
            save(root / kind / f"{i:02d}_copy.jpg", rgb, "JPEG", quality=85)


def split_tree(root: Path) -> None:
    rng = np.random.default_rng(1)
    for split, n in (("train", 4), ("val", 2)):
        for kind in ("h", "v"):
            for i in range(n):
                save(root / split / kind / f"{i}.png", pattern(rng, kind))


def build(root: Path, **kw: object) -> tuple[ImageRecords, FeatureCollector]:
    index = index_dataset(root)
    collector = FeatureCollector()
    qa = check_dataset(index, root, quality=False, on_decoded=collector)
    return build_records(index, qa, features=collector, **kw), collector  # type: ignore[arg-type]


def roles(meta: dict[str, object]) -> dict[str, str]:
    return {c["name"]: c["role"] for c in meta["columns"]}  # type: ignore[attr-defined]


# ---- building ------------------------------------------------------------------------------


def test_rows_columns_and_roles(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    index = index_dataset(root)
    collector = FeatureCollector()
    qa = check_dataset(index, root, on_decoded=collector)
    rec = build_records(index, qa, features=collector)
    assert len(collector) == len(rec.rows) == 12
    assert rec.column_names[:5] == ("image_id", "relpath", "label", "split", "group_id")
    assert rec.feature_columns == feature_names(DEFAULT_FAMILIES)
    assert len(rec.feature_columns) == N_DEFAULT == 188
    assert set(rec.feature_columns).isdisjoint(NEVER_FEATURES)
    assert rec.columns_with_role("id") == ("image_id",)
    assert rec.columns_with_role("path") == ("relpath",)
    assert rec.columns_with_role("target") == ("label",)
    assert rec.columns_with_role("group") == ("group_id",)
    assert rec.columns_with_role("split") == ("split",)
    qa_cols = set(rec.columns_with_role("qa"))
    assert {"status", "cluster_id", "low_detail", "blur_verdict", "blur_score"} <= qa_cols
    assert {c.role for c in rec.columns} <= set(ROLES)
    assert {c.dtype for c in rec.columns} <= set(DTYPES)
    rows = rec.to_rows()
    assert [r["relpath"] for r in rows] == sorted(r["relpath"] for r in rows)
    assert {r["label"] for r in rows} == {"h", "v"}
    assert {r["split"] for r in rows} == {"train", "val"}
    assert all(r["status"] == "ok" for r in rows)
    assert any(r["blur_score"] is not None for r in rows)  # quality numbers kept as QA
    matrix = rec.feature_matrix()
    assert matrix.shape == (12, 188)
    assert np.all(np.isfinite(matrix))
    with pytest.raises(InvalidParameterError):
        rec.columns_with_role("label")
    with pytest.raises(InvalidParameterError):
        rec.column("nope")


def test_collector_equals_second_decode_and_needs_no_files(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    index = index_dataset(root)
    collector = FeatureCollector(["color", "size"])
    qa = check_dataset(index, root, quality=False, on_decoded=collector)
    again = build_records(index, qa, features=["color", "size"], root=root)
    for path in root.rglob("*.png"):
        path.unlink()  # the collector already holds every feature: no file is read again
    first = build_records(index, qa, features=collector)
    assert first == again
    assert first.families == ("color", "size")
    assert len(first.feature_columns) == 27
    with pytest.raises(InvalidParameterError, match="missing"):
        build_records(index, qa)  # default families, no collector, no root
    none = build_records(index, qa, features=[])
    assert none.feature_columns == ()
    assert "records.no_features" in {c.code for c in none.caveats()}


def test_fixed_dims_for_different_sizes(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    for i, size in enumerate([(1, 1), (3, 200), (200, 3), (640, 480), (17, 23)]):
        save(tmp_path / f"{i}.png", pattern(rng, "h", size))
    rec, _ = build(tmp_path)
    assert len(rec.rows) == 5
    matrix = rec.feature_matrix()
    assert matrix.shape == (5, N_DEFAULT)
    assert np.all(np.isfinite(matrix))


def test_non_ok_images_are_excluded(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    good = (root / "train" / "h" / "0.png").read_bytes()
    (root / "train" / "h" / "cut.png").write_bytes(good[:150])  # sound header, no pixels
    index = index_dataset(root)
    qa = check_dataset(index, root, quality=False)
    rec = build_records(index, qa, root=root)
    assert len(rec.rows) == 12
    assert "train/h/cut.png" not in rec.column("relpath")
    assert rec.excluded == {"decode_failed": 1}
    assert "records.excluded" in {c.code for c in rec.caveats()}
    # a file that changes after the check is excluded when the features are re-decoded
    save(root / "val" / "v" / "0.png", pattern(np.random.default_rng(9), "v"))
    rec = build_records(index, qa, root=root)
    assert rec.excluded == {"decode_failed": 1, "recheck_changed": 1}
    assert len(rec.rows) == 11


def test_fingerprint_mismatch_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    index = index_dataset(root)
    qa = check_dataset(index, root, quality=False)
    save(root / "train" / "h" / "new.png", pattern(np.random.default_rng(7), "h"))
    other = index_dataset(root)
    with pytest.raises(InvalidParameterError, match="index_fingerprint"):
        build_records(other, qa, root=root)
    with pytest.raises(InvalidParameterError):
        build_records(qa, qa)  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        build_records(index, index)  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError, match="unknown"):
        build_records(index, qa, features=["deep"], root=root)


def test_quality_numbers_as_features(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    save(root / "train" / "h" / "tiny.png", pattern(np.random.default_rng(2), "h", (5, 5)))
    index = index_dataset(root)
    qa = check_dataset(index, root)
    rec = build_records(index, qa, features=["edges"], include_quality_as_features=True, root=root)
    quality = [c for c in rec.columns if c.family == "quality"]
    assert [c.name for c in quality] == [
        "feat.quality.blur_score",
        "feat.quality.exposure_mean_luma",
        "feat.quality.glare_fraction",
        "feat.quality.noise_sigma",
    ]
    assert all(c.role == "feature" and c.nullable for c in quality)
    assert dict(zip(rec.column_names, [c.role for c in rec.columns], strict=True))[
        "blur_score"
    ] == ("qa")
    assert rec.column("feat.quality.blur_score") == rec.column("blur_score")
    family = next(f for f in rec.sidecar()["feature_families"] if f["name"] == "quality")
    assert family["dims"] == 4
    assert "quality numbers" in family["description"]
    matrix = rec.feature_matrix()
    empty = sum(v is None for c in quality for v in rec.column(c.name))
    assert int(np.isnan(matrix).sum()) == empty
    tiny = rec.to_rows()[rec.column("relpath").index("train/h/tiny.png")]
    assert all(tiny[c.name] is None for c in quality)  # too small for the quality checks
    codes = {c.code for c in rec.caveats()}
    assert "records.quality_features" in codes
    assert "row(s) have empty quality features" in rec.summary()
    qa_off = check_dataset(index, root, quality=False)
    with pytest.raises(InvalidParameterError, match="quality"):
        build_records(index, qa_off, include_quality_as_features=True, root=root)


def test_leak_and_label_conflict_flags(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    (root / "val" / "v" / "dup.png").write_bytes((root / "train" / "h" / "0.png").read_bytes())
    rec, _ = build(root)
    rows = {r["relpath"]: r for r in rec.to_rows()}
    assert "val/v/dup.png" not in rows  # one row per image: its first file
    first = rows["train/h/0.png"]
    assert first["leak"] is True
    assert first["label_conflict"] is True
    assert first["label"] == "h"
    assert sum(r["leak"] for r in rows.values()) == 1
    codes = {c.code for c in rec.caveats()}
    assert {"records.leak", "records.label_conflict"} <= codes
    assert any("re-split by group_id" in s for s in rec.next_steps())


def test_limits(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    index = index_dataset(root)
    collector = FeatureCollector()
    qa = check_dataset(
        index, root, quality=False, limits=QALimits(max_images=5), on_decoded=collector
    )
    rec = build_records(index, qa, features=collector)
    assert len(rec.rows) == 5
    assert rec.excluded == {"not_checked": 7}
    assert rec.qa_truncated
    assert "records.incomplete" in {c.code for c in rec.caveats()}
    small = LoadLimits(max_pixels=100)
    rec = build_records(
        index, check_dataset(index, root, quality=False), root=root, load_limits=small
    )
    assert rec.rows == ()
    assert rec.excluded == {"recheck_too_large": 12}
    assert "records.empty" in {c.code for c in rec.caveats()}


def test_empty_dataset(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    rec, _ = build(tmp_path / "data")
    assert rec.rows == ()
    assert rec.feature_matrix().shape == (0, N_DEFAULT)
    rec.write(tmp_path / "out")
    assert read_records(tmp_path / "out") == rec
    assert "No usable image" in rec.summary()


# ---- files -----------------------------------------------------------------------------------


def test_round_trip_and_sidecar_schema(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    rec, _ = build(root, include_quality_as_features=False)
    out = tmp_path / "out"
    rec.write(out)
    assert sorted(p.name for p in out.iterdir()) == ["records.csv", "schema.json"]
    meta = json.loads((out / "schema.json").read_text("utf-8"))
    assert validate_records_schema(meta) == []
    assert meta["schema"] == RECORDS_SCHEMA_ID
    assert meta["producer"]["name"] == "aiimagekit"
    assert meta["rows"] == len(rec.rows)
    assert meta["index_fingerprint"] == rec.index_fingerprint
    assert meta["files"]["parquet"] is None
    fams = {f["name"]: f["dims"] for f in meta["feature_families"]}
    assert fams == {"color": 24, "texture": 10, "edges": 10, "hog": 144}
    assert all(c["normalisation"] for c in meta["columns"] if c["role"] == "feature")
    assert any("role is 'feature'" in s for s in meta["next_steps"])
    assert any("baseline" in s for s in meta["next_steps"])
    for path in (out, out / "schema.json", out / "records.csv"):
        assert read_records(path) == rec
    on_disk = json.loads((ROOT / "docs" / "records.schema.json").read_text("utf-8"))
    assert on_disk == RECORDS_SIDECAR_SCHEMA


def test_deterministic_bytes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    a, _ = build(root)
    b, _ = build(root)
    a.write(tmp_path / "a")
    b.write(tmp_path / "b")
    for name in ("records.csv", "schema.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    text = (tmp_path / "a" / "schema.json").read_text("utf-8")
    assert tmp_path.name not in text
    assert str(tmp_path) not in (tmp_path / "a" / "records.csv").read_text("utf-8")


def _sidecar(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    root = tmp_path / "data"
    split_tree(root)
    rec, _ = build(root)
    out = tmp_path / "out"
    rec.write(out)
    return out, json.loads((out / "schema.json").read_text("utf-8"))


def test_role_and_column_validation(tmp_path: Path) -> None:
    out, meta = _sidecar(tmp_path)
    cols = meta["columns"]

    def broken(change: object) -> list[str]:
        data = json.loads(json.dumps(meta))
        change(data)  # type: ignore[operator]
        return validate_records_schema(data)

    def col(name: str) -> int:
        return next(i for i, c in enumerate(cols) if c["name"] == name)  # type: ignore[union-attr]

    assert validate_records_schema(meta) == []
    assert validate_records_schema([]) == ["not an object"]
    assert broken(lambda d: d.pop("columns")) == ["missing columns"]
    assert broken(lambda d: d["columns"][col("label")].update(role="label"))
    assert broken(lambda d: d["columns"][col("label")].update(dtype="text"))
    assert broken(lambda d: d["columns"][col("relpath")].update(role="id"))  # two ids
    assert broken(lambda d: d["columns"][col("image_id")].update(role="meta"))  # no id
    assert broken(lambda d: d["columns"][col("split")].update(role="target"))  # two targets
    assert broken(lambda d: d["columns"][col("relpath")].update(role="feature"))  # not feat.
    assert broken(lambda d: d["columns"][col("feat.color.l_mean")].update(role="qa"))
    assert broken(lambda d: d["columns"][col("feat.color.l_mean")].update(family=None))
    assert broken(lambda d: d["columns"][col("status")].update(family="color"))
    assert broken(lambda d: d["columns"][col("feat.color.l_mean")].update(dtype="string"))
    assert broken(lambda d: d["columns"][col("label")].update(extra=1))
    assert broken(lambda d: d["columns"].append(dict(d["columns"][0])))  # repeated name
    assert broken(lambda d: d["feature_families"].pop())
    assert broken(lambda d: d.update(schema_version="2.0.0"))
    assert broken(lambda d: d.update(rows=-1))
    assert broken(lambda d: d["csv"].update(delimiter=";"))
    assert broken(lambda d: d["files"]["csv"].update(name="../records.csv"))
    assert broken(lambda d: d.update(index_fingerprint="x"))
    # read_records refuses a bad sidecar, a CSV that does not match it, and bad cells
    data = json.loads(json.dumps(meta))
    data["columns"][col("label")]["role"] = "label"
    (out / "schema.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="not a valid records schema"):
        read_records(out)
    (out / "schema.json").write_text(json.dumps(meta), encoding="utf-8")
    assert read_records(out).rows
    csv_bytes = (out / "records.csv").read_bytes()
    (out / "records.csv").write_bytes(csv_bytes.replace(b",train,", b",val,", 1))
    with pytest.raises(InvalidParameterError, match="SHA-256"):
        read_records(out)
    with pytest.raises(InvalidParameterError, match="cannot read"):
        read_records(tmp_path / "missing")


def test_bad_cells_are_refused(tmp_path: Path) -> None:
    out, meta = _sidecar(tmp_path)
    text = (out / "records.csv").read_text("utf-8")
    header, first, *rest = text.splitlines(keepends=True)
    cells = next(csv.reader([first]))
    cases = {
        "not a float64": (header.split(",").index("feat.color.l_mean"), "abc"),
        "must not be empty": (0, ""),
        "not true/false": (header.split(",").index("low_detail"), "yes"),
        "not a int64": (header.split(",").index("width"), "1.5"),
    }
    for message, (k, value) in cases.items():
        bad = list(cells)
        bad[k] = value
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerow(bad)
        data = (header + buf.getvalue() + "".join(rest)).encode("utf-8")
        (out / "records.csv").write_bytes(data)
        side = json.loads(json.dumps(meta))
        import hashlib

        side["files"]["csv"].update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        (out / "schema.json").write_text(json.dumps(side), encoding="utf-8")
        with pytest.raises(InvalidParameterError, match=message):
            read_records(out)


def test_arabic_labels_and_formula_escaping(tmp_path: Path) -> None:
    root = tmp_path / "data"
    rng = np.random.default_rng(11)
    names = {"قطة": ["=SUM(A1).png", "+1.png", "صورة.png"], "-كلب": ["@a.png", "'q.png", "b.png"]}
    for label, files in names.items():
        for name in files:
            save(root / label / name, pattern(rng, "h" if label == "قطة" else "v"))
    rec, _ = build(root)
    out = tmp_path / "out"
    rec.write(out)
    raw = (out / "records.csv").read_text("utf-8")
    assert "قطة" in raw
    assert "'-كلب" in raw  # a label starting with - is escaped
    assert ",قطة/'=SUM" not in raw  # inside a path: the cell starts with the label, not =
    with (out / "records.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for name, value in row.items():
            if value[:1] in ("=", "+", "@") or (value[:1] == "-" and name == "label"):
                raise AssertionError(f"unescaped cell {name}={value!r}")
    negatives = [v for r in rows for k, v in r.items() if k.startswith("feat.") and v[:1] == "-"]
    assert negatives  # numbers stay numbers (a* and b* means can be negative)
    back = read_records(out)
    assert back == rec
    assert set(back.column("label")) == {"قطة", "-كلب"}
    # flat layout: the relpath cell itself starts with the formula character
    flat = tmp_path / "flat"
    save(flat / "=cmd.png", pattern(rng, "h"))
    save(flat / "ok.png", pattern(rng, "v"))
    rec, _ = build(flat)
    rec.write(tmp_path / "flat_out")
    raw = (tmp_path / "flat_out" / "records.csv").read_text("utf-8")
    assert ",'=cmd.png," in raw
    assert read_records(tmp_path / "flat_out").column("relpath") == ("=cmd.png", "ok.png")


def test_parquet_is_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "data"
    split_tree(root)
    rec, _ = build(root)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "pyarrow", None)  # as if pyarrow were not installed
        with pytest.raises(InvalidParameterError, match="pyarrow"):
            rec.write(tmp_path / "no", parquet=True)
    pq = pytest.importorskip("pyarrow.parquet")
    rec.write(tmp_path / "pq", parquet=True)
    meta = json.loads((tmp_path / "pq" / "schema.json").read_text("utf-8"))
    assert meta["files"]["parquet"] == "records.parquet"
    assert validate_records_schema(meta) == []
    table = pq.read_table(tmp_path / "pq" / "records.parquet")
    assert table.column_names == list(rec.column_names)
    assert table.column("feat.hog.hog_000").to_pylist() == list(rec.column("feat.hog.hog_000"))
    assert table.column("label").to_pylist() == list(rec.column("label"))
    assert read_records(tmp_path / "pq") == rec


# ---- the contract, end to end ----------------------------------------------------------------


def _read_like_a_consumer(folder: Path) -> tuple[list[str], np.ndarray, list[str], list[str]]:
    """Only the stdlib and the sidecar: the feature list comes from the roles, never from
    the column names."""
    meta = json.loads((folder / "schema.json").read_text("utf-8"))
    role = {c["name"]: c["role"] for c in meta["columns"]}
    features = [n for n, r in role.items() if r == "feature"]
    target = next(n for n, r in role.items() if r == "target")
    group = next(n for n, r in role.items() if r == "group")
    with (folder / meta["files"]["csv"]["name"]).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    x = np.array([[float(r[f]) for f in features] for r in rows])
    return features, x, [r[target] for r in rows], [r[group] for r in rows]


def _group_folds(groups: list[str], k: int) -> list[np.ndarray]:
    """Deterministic group k-fold: whole groups, balanced by size."""
    sizes: dict[str, int] = {}
    for g in groups:
        sizes[g] = sizes.get(g, 0) + 1
    load = [0] * k
    fold_of: dict[str, int] = {}
    for g in sorted(sizes, key=lambda g: (-sizes[g], g)):
        f = load.index(min(load))
        fold_of[g] = f
        load[f] += sizes[g]
    arr = np.array([fold_of[g] for g in groups])
    return [np.flatnonzero(arr == f) for f in range(k)]


def test_contract_stdlib_grouped_cross_validation(tmp_path: Path) -> None:
    root = tmp_path / "data"
    two_class_tree(root, per_class=20)
    rec, _ = build(root)
    assert len(rec.rows) == 80
    groups = rec.column("group_id")
    assert len(set(groups)) == 40  # each image with its JPEG copy
    rec.write(tmp_path / "out")
    features, x, y, g = _read_like_a_consumer(tmp_path / "out")
    assert not set(features) & NEVER_FEATURES
    meta = json.loads((tmp_path / "out" / "schema.json").read_text("utf-8"))
    by_role = roles(meta)
    assert all(by_role[f] == "feature" for f in features)
    assert not [
        n for n, r in by_role.items() if r in ("id", "path", "qa", "meta") and n in features
    ]
    labels = np.array(y)
    correct = 0
    for test in _group_folds(g, 5):
        train = np.setdiff1d(np.arange(len(y)), test)
        assert not {g[i] for i in test} & {g[i] for i in train}  # no group straddles folds
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-9
        z = (x - mu) / sd
        centres = {c: z[train][labels[train] == c].mean(0) for c in ("h", "v")}
        for i in test:
            pred = min(centres, key=lambda c: float(np.sum((z[i] - centres[c]) ** 2)))
            correct += pred == labels[i]
    accuracy = correct / len(y)
    assert accuracy >= 0.85, accuracy  # chance is 0.5


def test_contract_pandas_scikit_learn(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    model_selection = pytest.importorskip("sklearn.model_selection")
    linear = pytest.importorskip("sklearn.linear_model")
    pipeline = pytest.importorskip("sklearn.pipeline")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    root = tmp_path / "data"
    two_class_tree(root, per_class=20, seed=3)
    rec, _ = build(root)
    rec.write(tmp_path / "out")
    meta = json.loads((tmp_path / "out" / "schema.json").read_text("utf-8"))
    columns = meta["columns"]
    features = [c["name"] for c in columns if c["role"] == "feature"]
    target = next(c["name"] for c in columns if c["role"] == "target")
    group = next(c["name"] for c in columns if c["role"] == "group")
    text = [c["name"] for c in columns if c["dtype"] == "string"]
    frame = pd.read_csv(tmp_path / "out" / "records.csv", dtype={c: str for c in text})
    assert not set(features) & NEVER_FEATURES
    model = pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear.LogisticRegression(max_iter=2000)
    )
    scores = model_selection.cross_val_score(
        model,
        frame[features],
        frame[target],
        groups=frame[group],
        cv=model_selection.GroupKFold(n_splits=5),
    )
    assert float(scores.mean()) >= 0.85, scores


def test_command_line_tool(tmp_path: Path) -> None:
    root = tmp_path / "data"
    split_tree(root)
    out = tmp_path / "out"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "build_records.py"),
            str(root),
            "--out",
            str(out),
            "--features",
            "color,size",
            "--no-quality",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "Image records" in run.stdout
    rec = read_records(out)
    assert len(rec.rows) == 12
    assert rec.families == ("color", "size")
    assert "records.size_features" in {c.code for c in rec.caveats()}
