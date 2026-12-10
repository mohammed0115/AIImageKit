"""Dataset QA (I2): decoding, perceptual hash, near-duplicate clusters, groups, leakage,
label conflicts, per-label numbers, limits, determinism and serialisation.

Every image is generated here (smooth random scenes saved with Pillow) in a temp folder.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from aiimagekit import InvalidImageError, InvalidParameterError, LoadLimits
from aiimagekit.dataset import (
    QA_IMAGE_FIELDS,
    QA_JSON_SCHEMA,
    QA_SCHEMA_ID,
    DatasetIndex,
    DatasetQA,
    ImageRecord,
    QAImage,
    QALimits,
    check_dataset,
    hamming,
    index_dataset,
    index_fingerprint,
    perceptual_hash,
    validate_qa,
)
from aiimagekit.dataset.phash import link_near

ROOT = Path(__file__).resolve().parent.parent
_SEED = itertools.count(100)


def scene(seed: int, size: tuple[int, int] = (160, 120)) -> np.ndarray:
    """RGB uint8 scene: smooth random colour fields at three scales plus a few discs."""
    w, h = size
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), np.float32)
    for sigma in (20.0, 8.0, 3.0):
        noise = rng.normal(0.0, 1.0, (h, w, 3)).astype(np.float32)
        base += cv2.GaussianBlur(noise, (0, 0), sigma) * sigma
    for _ in range(4):
        colour = tuple(int(c) for c in rng.integers(0, 256, 3))
        centre = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(base, centre, int(rng.integers(5, h // 3)), colour, -1)
    base = (base - base.min()) / (base.max() - base.min()) * 200.0 + 20.0
    out: np.ndarray = base.astype(np.uint8)
    return out


def save(path: Path, rgb: np.ndarray, fmt: str = "PNG", **kw: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format=fmt, **kw)
    return path


def new(path: Path, size: tuple[int, int] = (160, 120), fmt: str = "PNG") -> np.ndarray:
    rgb = scene(next(_SEED), size)
    save(path, rgb, fmt)
    return rgb


def jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(buf).convert("RGB"))


def resized(rgb: np.ndarray, factor: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    out: np.ndarray = cv2.resize(
        rgb, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA
    )
    return out


def brighter(rgb: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(rgb.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def by_rel(qa: DatasetQA) -> dict[str, QAImage]:
    return {i.relpath: i for i in qa.images}


def group_of(qa: DatasetQA, index: DatasetIndex) -> dict[str, str | None]:
    return qa.group_ids(index)


# ---- perceptual hash ---------------------------------------------------------------------


def test_perceptual_hash_tolerates_edits_and_separates_scenes() -> None:
    for seed in range(10):
        rgb = scene(seed)
        h = perceptual_hash(rgb[:, :, ::-1].copy()).value
        edits = {
            "half size": resized(rgb, 0.5),
            "double size": resized(rgb, 2.0),
            "jpeg q60": jpeg_roundtrip(rgb, 60),
            "brighter +15": brighter(rgb, 15),
            "all three": jpeg_roundtrip(brighter(resized(rgb, 0.6), 12), 70),
        }
        for name, edited in edits.items():
            d = hamming(h, perceptual_hash(edited[:, :, ::-1].copy()).value)
            assert d <= 8, (seed, name, d)
        mirrored = perceptual_hash(rgb[:, ::-1, ::-1].copy()).value
        assert hamming(h, mirrored) > 8  # a mirror image is not a near-duplicate
    # False-positive guard: 40 different scenes, every pair further apart than 8 bits.
    hashes = [perceptual_hash(scene(1000 + s)).value for s in range(40)]
    closest = min(hamming(a, b) for a, b in itertools.combinations(hashes, 2))
    assert closest > 8


def test_perceptual_hash_low_detail_and_format() -> None:
    flat = np.full((50, 60, 3), 120, np.uint8)
    ph = perceptual_hash(flat)
    assert ph.low_detail
    assert len(ph.hex) == 16
    assert not perceptual_hash(scene(3)).low_detail
    assert perceptual_hash(np.zeros((1, 1), np.uint8)).low_detail  # 1 x 1 works
    with pytest.raises(InvalidImageError):
        perceptual_hash(np.zeros((4, 4), np.float32))


def _components_brute(values: list[int], t: int) -> list[int]:
    parent = list(range(len(values)))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in itertools.combinations(range(len(values)), 2):
        if hamming(values[i], values[j]) <= t:
            a, b = find(i), find(j)
            parent[max(a, b)] = min(a, b)
    return [find(i) for i in range(len(values))]


@pytest.mark.parametrize("threshold", [0, 3, 8, 14, 15, 20])
def test_link_near_equals_brute_force(threshold: int) -> None:
    rng = np.random.default_rng(threshold)
    base = [int(x) for x in rng.integers(0, 2**63, 120, dtype=np.uint64)]
    values = list(base)
    for v in base[:40]:  # plant near copies with 1..threshold+2 flipped bits
        flips = rng.choice(64, size=int(rng.integers(1, threshold + 3)), replace=False)
        values.append(v ^ sum(1 << int(b) for b in flips))
    values = sorted(set(values))
    result = link_near(np.array(values, dtype=np.uint64), threshold, 10**9)
    assert result.complete
    assert list(result.component) == _components_brute(values, threshold)
    assert result.method == (
        "all_pairs" if threshold > 14 else f"multi_index_{threshold + 1}_blocks"
    )


def test_link_near_cap_is_deterministic() -> None:
    values = np.array(sorted({(1 << 63) | i for i in range(300)}), dtype=np.uint64)
    first = link_near(values, 8, 5_000)
    second = link_near(values, 8, 5_000)
    assert not first.complete
    assert first == second
    assert first.pair_checks <= 5_000


# ---- clusters and groups -----------------------------------------------------------------


def _variants(root: Path) -> np.ndarray:
    rgb = new(root / "a.png", (200, 150))
    (root / "a_copy.png").write_bytes((root / "a.png").read_bytes())
    save(root / "a_small.jpg", jpeg_roundtrip(resized(rgb, 0.5), 75), "JPEG", quality=75)
    save(root / "a_bright.png", brighter(rgb, 15))
    for i in range(10):
        new(root / f"other_{i}.png", (200, 150))
    return rgb


def test_exact_and_near_duplicates_share_a_group(tmp_path: Path) -> None:
    _variants(tmp_path)
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path)
    rel = by_rel(qa)
    groups = group_of(qa, index)
    family = {"a.png", "a_copy.png", "a_small.jpg", "a_bright.png"}
    assert len({groups[p] for p in family}) == 1
    a_id = next(r.image_id for r in index.records if r.relpath == "a.png")
    gid = groups["a.png"]
    ids = {r.image_id for r in index.records if r.relpath in family}
    assert gid == min(i for i in ids if i is not None)  # smallest member image_id
    assert len(ids) == 3  # a.png and a_copy.png are one image
    others = {groups[f"other_{i}.png"] for i in range(10)}
    assert len(others) == 10  # no false clustering
    assert gid not in others
    assert rel["a.png"].n_files == 2
    assert qa.exact_duplicate_images() == 1
    assert list(qa.clusters().values()) == [tuple(sorted(i for i in ids if i))]
    assert a_id in qa.clusters()[gid]
    codes = {c.code for c in qa.caveats()}
    assert {"qa.exact_duplicates", "qa.near_duplicates"} <= codes
    assert "qa.split_leakage" not in codes
    # group_id is stable: same result again, and adding an unrelated image changes nothing
    new(tmp_path / "zz_extra.png", (200, 150))
    index2 = index_dataset(tmp_path)
    groups2 = group_of(check_dataset(index2, tmp_path), index2)
    assert {k: v for k, v in groups2.items() if k in groups} == groups


def test_threshold_zero_keeps_only_identical_hashes(tmp_path: Path) -> None:
    _variants(tmp_path)
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path, hamming_threshold=0, quality=False)
    rel = {i.relpath: i for i in qa.images}
    for a, b in itertools.combinations(sorted(rel), 2):
        same_hash = rel[a].phash == rel[b].phash
        assert (rel[a].group_id == rel[b].group_id) == same_hash, (a, b)


def test_low_detail_images_are_not_clustered(tmp_path: Path) -> None:
    save(tmp_path / "grey.png", np.full((40, 40, 3), 128, np.uint8))
    save(tmp_path / "red.png", np.full((40, 40, 3), (200, 30, 30), np.uint8))
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path, quality=False)
    assert all(i.low_detail for i in qa.images)
    assert len({i.group_id for i in qa.images}) == 2
    assert "qa.low_detail" in {c.code for c in qa.caveats()}


# ---- leakage and label conflicts ---------------------------------------------------------


def _split_tree(root: Path) -> None:
    for split, n in (("train", 4), ("val", 2), ("test", 2)):
        for label in ("cat", "dog"):
            for i in range(n):
                new(root / split / label / f"{i}.png")


def test_leakage_across_splits(tmp_path: Path) -> None:
    _split_tree(tmp_path)
    exact = tmp_path / "train" / "cat" / "0.png"
    (tmp_path / "val" / "cat" / "leak_exact.png").write_bytes(exact.read_bytes())
    rgb = np.asarray(Image.open(tmp_path / "train" / "dog" / "1.png").convert("RGB"))
    save(tmp_path / "test" / "dog" / "leak_near.jpg", jpeg_roundtrip(resized(rgb, 0.7), 80))
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path, quality=False)
    assert qa.leaks_total == 2
    leaks = {g.links: g for g in qa.leaks}
    assert set(leaks) == {("exact",), ("near",)}
    ex = leaks[("exact",)]
    assert ex.by_split == {"train": 1, "val": 1}
    assert (ex.n_files, ex.n_images) == (2, 1)
    assert set(ex.examples) == {"train/cat/0.png", "val/cat/leak_exact.png"}
    near = leaks[("near",)]
    assert near.by_split == {"test": 1, "train": 1}
    assert near.n_images == 2
    assert near.examples == ("test/dog/leak_near.jpg", "train/dog/1.png")
    groups = group_of(qa, index)
    assert groups["test/dog/leak_near.jpg"] == groups["train/dog/1.png"] == near.group_id
    assert "qa.split_leakage" in {c.code for c in qa.caveats()}
    steps = " ".join(qa.next_steps())
    assert "group_id as the group column" in steps
    assert "single split" in steps
    assert not qa.label_conflicts  # same labels on both sides


def test_label_conflicts(tmp_path: Path) -> None:
    for label in ("cat", "dog"):
        for i in range(3):
            new(tmp_path / label / f"{i}.png")
    (tmp_path / "dog" / "same.png").write_bytes((tmp_path / "cat" / "0.png").read_bytes())
    rgb = np.asarray(Image.open(tmp_path / "cat" / "1.png").convert("RGB"))
    save(tmp_path / "dog" / "close.png", brighter(rgb, 10))
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path, quality=False)
    assert qa.label_conflicts_total == 2
    kinds = {c.links: c for c in qa.label_conflicts}
    assert set(kinds) == {("exact",), ("near",)}
    assert kinds[("exact",)].by_label == {"cat": 1, "dog": 1}
    assert kinds[("near",)].examples == ("cat/1.png", "dog/close.png")
    assert "qa.label_conflicts" in {c.code for c in qa.caveats()}
    assert qa.leaks_total == 0  # no splits
    assert not qa.split


def test_declared_groups_join_images(tmp_path: Path) -> None:
    new(tmp_path / "s1_a.png")
    new(tmp_path / "s1_b.png")
    new(tmp_path / "s2_a.png")
    (tmp_path / "list.csv").write_text(
        "path,label,split,group\n"
        "s1_a.png,x,train,subject-1\n"
        "s1_b.png,x,test,subject-1\n"
        "s2_a.png,x,train,subject-2\n",
        encoding="utf-8",
    )
    index = index_dataset(tmp_path, manifest=tmp_path / "list.csv")
    qa = check_dataset(index, tmp_path, quality=False)
    rel = {i.relpath: i for i in qa.images}
    assert rel["s1_a.png"].group_id == rel["s1_b.png"].group_id
    assert rel["s1_a.png"].cluster_id != rel["s1_b.png"].cluster_id
    assert rel["s2_a.png"].group_id == rel["s2_a.png"].image_id
    assert [g.links for g in qa.leaks] == [("declared",)]


# ---- decoding problems -------------------------------------------------------------------


def test_decode_failure_after_sound_header(tmp_path: Path) -> None:
    new(tmp_path / "good.png")
    data = save(tmp_path / "cut.png", scene(7)).read_bytes()
    (tmp_path / "cut.png").write_bytes(data[: len(data) // 2])  # header intact, pixels cut
    index = index_dataset(tmp_path)
    assert all(r.ok for r in index.records)  # headers only: the index calls it ok
    qa = check_dataset(index, tmp_path)
    rel = {i.relpath: i for i in qa.images}
    bad = rel["cut.png"]
    assert bad.status == "decode_failed"
    assert bad.detail
    assert bad.group_id is None
    assert bad.phash is None
    assert rel["good.png"].usable
    assert "qa.decode_problems" in {c.code for c in qa.caveats()}
    assert qa.group_ids(index)["cut.png"] is None


def test_changed_unreadable_and_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "data"
    new(root / "a.png")
    new(root / "b.png")
    new(root / "c.png")
    index = index_dataset(root)
    new(root / "a.png")  # rewritten after indexing
    (root / "b.png").unlink()  # gone
    c = next(r for r in index.records if r.relpath == "c.png")
    outside = ImageRecord(**{**c.__dict__, "relpath": "../c.png", "image_id": "f" * 64})
    tampered = DatasetIndex(
        records=(*index.records, outside), layout="flat", settings=index.settings
    )
    qa = check_dataset(tampered, root, quality=False)
    status = {i.relpath: i.status for i in qa.images}
    assert status == {
        "a.png": "changed",
        "b.png": "unreadable",
        "c.png": "ok",
        "../c.png": ("outside_root"),
    }


def test_load_limits_apply(tmp_path: Path) -> None:
    new(tmp_path / "big.png", (160, 120))
    new(tmp_path / "small.png", (40, 30))
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path, load_limits=LoadLimits(max_pixels=5_000), quality=False)
    status = {i.relpath: i.status for i in qa.images}
    assert status == {"big.png": "too_large", "small.png": "ok"}
    assert qa.settings["load_limits"]["max_pixels"] == 5_000


# ---- balance and per-label numbers -------------------------------------------------------


def test_imbalance_and_class_stats(tmp_path: Path) -> None:
    for i in range(12):
        new(tmp_path / "many" / f"{i}.png", (120, 90))
    new(tmp_path / "few" / "0.jpg", (240, 120), "JPEG")
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path)
    bal = qa.balance()
    assert bal["by_label"] == {"few": 1, "many": 12}
    assert bal["imbalance_ratio"] == 12.0
    assert bal["smallest"][0] == {"label": "few", "decoded": 1}
    codes = {c.code for c in qa.caveats()}
    assert {
        "qa.label_imbalance",
        "qa.few_images_per_label",
        "qa.size_differs_by_label",
        "qa.format_differs_by_label",
        "qa.mixed_formats",
    } <= codes
    stats = {c.label: c for c in qa.classes}
    many, few = stats["many"], stats["few"]
    assert many.counts["decoded"] == 12
    assert many.counts["clusters"] == 12
    assert many.size["width"] == {"min": 120.0, "median": 120.0, "max": 120.0}
    assert many.size["aspect"]["median"] == pytest.approx(4 / 3, abs=1e-4)
    assert few.size["aspect"] == {"min": 2.0, "median": 2.0, "max": 2.0}
    assert few.formats == {"JPEG": 1}
    assert many.modes == {"RGB": 12}
    for check in ("blur", "exposure", "glare", "noise"):
        assert many.quality[check]["measured"] <= 12
        assert set(many.quality[check]) >= {"measured", "failed", "median"}
    assert many.quality["exposure"]["statuses"]
    assert many.quality["exposure"]["median"] is not None
    text = qa.summary()
    assert "Labels (decoded): few 1, many 12; largest / smallest 12.00" in text
    assert "Next steps:" in text


def test_quality_differs_by_label(tmp_path: Path) -> None:
    for i in range(4):
        new(tmp_path / "sharp" / f"{i}.png")
        rgb = scene(500 + i)
        dark = (rgb.astype(np.float32) * 0.08).astype(np.uint8)
        save(tmp_path / "dark" / f"{i}.png", dark)
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path)
    stats = {c.label: c for c in qa.classes}
    assert stats["dark"].fail_share("exposure") == 1.0
    assert stats["sharp"].fail_share("exposure") == 0.0
    assert "qa.exposure_differs_by_label" in {c.code for c in qa.caveats()}


def test_quality_off(tmp_path: Path) -> None:
    new(tmp_path / "a.png")
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path, quality=False)
    (img,) = qa.images
    assert img.blur_score is None
    assert img.exposure_verdict is None
    assert qa.classes[0].quality["blur"] == {"measured": 0, "failed": 0, "median": None}
    assert qa.settings["quality"] is False
    assert qa.settings["quality_thresholds"] is None


# ---- limits and arguments ----------------------------------------------------------------


def test_limits(tmp_path: Path) -> None:
    _split_tree(tmp_path)
    for split in ("val", "test"):
        src = tmp_path / "train" / "cat" / f"{0 if split == 'val' else 1}.png"
        (tmp_path / split / "cat" / "copy.png").write_bytes(src.read_bytes())
    index = index_dataset(tmp_path)
    capped = check_dataset(index, tmp_path, limits=QALimits(max_images=3), quality=False)
    assert sum(1 for i in capped.images if i.status == "not_checked") == len(capped.images) - 3
    assert capped.limits_reached == ("max_images",)
    assert capped.truncated
    assert "qa.max_images" in {c.code for c in capped.caveats()}
    listed = check_dataset(index, tmp_path, limits=QALimits(max_listed=1), quality=False)
    assert listed.leaks_total == 2
    assert len(listed.leaks) == 1
    assert "max_listed" in listed.limits_reached
    one = check_dataset(index, tmp_path, limits=QALimits(max_examples=1), quality=False)
    assert all(len(g.examples) == 1 for g in one.leaks)
    for bad in ({"max_images": 0}, {"max_pair_checks": -1}, {"max_listed": True}):
        with pytest.raises(InvalidParameterError):
            QALimits(**bad)


def test_pair_check_limit(tmp_path: Path) -> None:
    for i in range(20):
        new(tmp_path / f"{i:02d}.png")
    index = index_dataset(tmp_path)
    full = check_dataset(index, tmp_path, quality=False)
    assert full.near_duplicates_complete
    assert full.pair_checks > 1  # 20 hashes share some 7-bit block values
    capped = check_dataset(index, tmp_path, quality=False, limits=QALimits(max_pair_checks=1))
    assert not capped.near_duplicates_complete
    assert capped.pair_checks <= 1
    assert "max_pair_checks" in capped.limits_reached
    assert "INCOMPLETE" in capped.summary()


def test_bad_arguments(tmp_path: Path) -> None:
    new(tmp_path / "a.png")
    index = index_dataset(tmp_path)
    for bad in (-1, 25, 8.0, True):
        with pytest.raises(InvalidParameterError, match="hamming_threshold"):
            check_dataset(index, tmp_path, hamming_threshold=bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError, match="root"):
        check_dataset(index, tmp_path / "missing")
    with pytest.raises(InvalidParameterError, match="DatasetIndex"):
        check_dataset({"records": []}, tmp_path)  # type: ignore[arg-type]


def test_empty_index(tmp_path: Path) -> None:
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path)
    assert qa.images == ()
    assert qa.caveats()[0].code == "qa.no_images"
    assert "0 distinct image(s)" in qa.summary()


# ---- Arabic, determinism, serialisation --------------------------------------------------


def test_arabic_labels(tmp_path: Path) -> None:
    for label in ("قطة", "كلب"):
        for i in range(2):
            new(tmp_path / "train" / label / f"صورة_{i}.png")
    (tmp_path / "test" / "كلب").mkdir(parents=True)
    (tmp_path / "test" / "كلب" / "نسخة.png").write_bytes(
        (tmp_path / "train" / "قطة" / "صورة_0.png").read_bytes()
    )
    index = index_dataset(tmp_path)
    qa = check_dataset(index, tmp_path, quality=False)
    assert [c.label for c in qa.classes] == ["قطة", "كلب"]
    assert qa.label_conflicts[0].by_label == {"قطة": 1, "كلب": 1}
    assert qa.leaks[0].by_split == {"test": 1, "train": 1}
    assert "قطة" in qa.summary()
    out = tmp_path / "qa.jsonl"
    qa.to_jsonl(out)
    assert "قطة" in out.read_text(encoding="utf-8")  # not escaped
    assert DatasetQA.from_jsonl(out) == qa


def _mixed(root: Path) -> None:
    _split_tree(root)
    (root / "val" / "dog" / "copy.png").write_bytes((root / "train" / "cat" / "2.png").read_bytes())
    data = save(root / "train" / "dog" / "cut.png", scene(9)).read_bytes()
    (root / "train" / "dog" / "cut.png").write_bytes(data[: len(data) // 3])
    new(root / "test" / "cat" / "x.jpg", fmt="JPEG")


def test_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _mixed(root)
    index = index_dataset(root)
    first, second = check_dataset(index, root), check_dataset(index_dataset(root), root)
    assert first.to_json() == second.to_json()
    assert first.summary() == second.summary()
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.to_jsonl(a)
    second.to_jsonl(b)
    assert a.read_bytes() == b.read_bytes()
    text = a.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert tmp_path.name not in text
    rels = [i.relpath for i in first.images]
    assert rels == sorted(rels)


def test_round_trip_and_schema(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _mixed(root)
    index = index_dataset(root)
    qa = check_dataset(index, root)
    out = tmp_path / "qa.jsonl"
    qa.to_jsonl(out)
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "header"
    assert lines[0]["schema"] == QA_SCHEMA_ID
    assert {x["type"] for x in lines[1:]} == {"image", "class", "leak", "label_conflict"}
    back = DatasetQA.from_jsonl(out)
    assert back == qa
    assert back.to_dict() == qa.to_dict()
    assert back.settings == qa.settings
    payload = json.loads(qa.to_json())
    assert validate_qa(payload) == []
    assert [tuple(i) for i in qa.to_dict()["images"]] == [QA_IMAGE_FIELDS] * len(qa.images)
    on_disk = json.loads((ROOT / "docs" / "dataset_qa.schema.json").read_text("utf-8"))
    assert on_disk == QA_JSON_SCHEMA
    assert validate_qa(dict(payload, schema_version="2.0.0")) != []
    assert validate_qa(dict(payload, leaks_total=-1)) != []
    broken = json.loads(qa.to_json())
    broken["images"][0]["status"] = "fine"
    assert validate_qa(broken) != []
    with pytest.raises(InvalidParameterError):
        DatasetQA.from_dict(broken)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"type": "image"}) + "\n", encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="header"):
        DatasetQA.from_jsonl(bad)


def test_index_fingerprint_and_group_ids(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _mixed(root)
    index = index_dataset(root)
    qa = check_dataset(index, root, quality=False)
    assert qa.index_fingerprint == index_fingerprint(index)
    path = tmp_path / "index.jsonl"
    index.to_jsonl(path)
    assert index_fingerprint(DatasetIndex.from_jsonl(path)) == qa.index_fingerprint
    groups = qa.group_ids(index)
    assert set(groups) == {r.relpath for r in index.records}
    assert groups["train/cat/2.png"] == groups["val/dog/copy.png"]
    assert groups["train/dog/cut.png"] is None


def test_command_line_tool(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _split_tree(root)
    out = tmp_path / "qa.jsonl"
    run = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_dataset.py"), str(root), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "Dataset QA" in run.stdout
    assert DatasetQA.from_jsonl(out).leaks_total == 0


def test_decoded_hook(tmp_path: Path) -> None:
    # Last in the file: new() draws scene seeds from a shared counter.
    root = tmp_path / "data"
    _mixed(root)
    index = index_dataset(root)
    seen: list[tuple[str, tuple[int, ...], bool]] = []

    def hook(image_id: str, bgr: np.ndarray) -> None:
        seen.append((image_id, bgr.shape, bool(bgr.flags.writeable)))

    qa = check_dataset(index, root, quality=False, on_decoded=hook)
    assert sorted(i for i, _, _ in seen) == sorted(i.image_id for i in qa.usable_images)
    assert all(not writeable for _, _, writeable in seen)
    by_id = {i.image_id: i for i in qa.images}
    assert all(shape == (by_id[i].height, by_id[i].width, 3) for i, shape, _ in seen)
    assert qa == check_dataset(index, root, quality=False)  # the hook changes nothing

    def boom(image_id: str, bgr: np.ndarray) -> None:
        raise RuntimeError("from the hook")

    with pytest.raises(RuntimeError, match="from the hook"):
        check_dataset(index, root, quality=False, on_decoded=boom)
