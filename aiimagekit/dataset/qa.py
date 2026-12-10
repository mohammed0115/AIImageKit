"""``check_dataset``: decode every usable image of a ``DatasetIndex`` and check the dataset.

Built on the index (the folder is not walked again): each distinct ``image_id`` whose record
is ``ok`` is read once (its first file by relpath), its bytes are checked against the
index's SHA-256, decoded by ``load_image`` under ``LoadLimits``, hashed (DCT perceptual hash)
and, by default, measured by ``assess_quality``. Then images are clustered by Hamming
distance, groups are formed, and leaks between splits, label conflicts and per-label numbers
are computed. Nothing about one file raises: it becomes a ``QAImage.status``.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .._version import __version__
from ..core.exceptions import (
    AIImageKitError,
    ImageTooLargeError,
    InvalidParameterError,
    UnsupportedFormatError,
)
from ..core.limits import LoadLimits
from ..io.loader import LoadedImage, load_image
from ..quality.report import QualityThresholds, assess_quality
from .indexer import _inside
from .model import DatasetIndex, ImageRecord
from .phash import link_near, perceptual_hash
from .qa_model import (
    QUALITY_CHECKS,
    ClassStats,
    DatasetQA,
    LabelConflict,
    LeakGroup,
    QAImage,
)

#: Default near-duplicate threshold: Hamming distance <= 8 of 64 bits (D-055).
DEFAULT_HAMMING_THRESHOLD = 8
#: Largest threshold accepted (distinct images are typically 22-32 bits apart; D-055).
MAX_HAMMING_THRESHOLD = 24
_MAX_DETAIL = 200
#: ``assess_quality`` needs at least 8 x 8 pixels; smaller images keep null quality fields.
_MIN_QUALITY_SIDE = 8

#: ``check_dataset(on_decoded=)``: called as ``hook(image_id, bgr)`` once per decoded image.
DecodedHook = Callable[[str, npt.NDArray[np.uint8]], None]


@dataclass(frozen=True)
class QALimits:
    """Caps on ``check_dataset``. Reaching one is reported in ``DatasetQA.limits_reached``
    (never a silent partial result)."""

    #: Distinct images decoded, at most; the rest get status ``not_checked``.
    max_images: int = 200_000
    #: Hash comparisons in the near-duplicate search, at most; past it the search stops.
    max_pair_checks: int = 2_000_000_000
    #: Example relpaths kept per leak or label conflict.
    max_examples: int = 5
    #: Leaks and label conflicts listed, at most each (the totals stay exact).
    max_listed: int = 10_000

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise InvalidParameterError(f"QALimits.{name} must be a positive integer")


def index_fingerprint(index: DatasetIndex) -> str:
    """SHA-256 (hex) of the index records (relpath, image_id, label, split, group, status,
    ...) in canonical JSON: the same records give the same fingerprint."""
    payload = json.dumps(
        index.to_records(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---- reading and decoding ---------------------------------------------------------------


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_DETAIL else text[: _MAX_DETAIL - 3] + "..."


def _resolve(root: str, relpath: str) -> str | None:
    """Absolute path of ``relpath`` below ``root``, or ``None`` if it would leave the root."""
    if not relpath or os.path.isabs(relpath) or relpath.startswith(("/", "\\")):
        return None
    if os.path.splitdrive(relpath)[0]:
        return None
    path = os.path.realpath(os.path.join(root, *relpath.split("/")))
    return path if _inside(path, root) and path != root else None


def _rounded(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def read_and_decode(
    root: str, relpath: str, image_id: str, lim: LoadLimits
) -> tuple[str, str, LoadedImage | None]:
    """Read ``relpath`` below ``root``, check its SHA-256 against ``image_id`` and decode it.

    Returns ``("ok", "", image)`` or ``(status, detail, None)`` with a ``QA_STATUSES`` code;
    never raises for a problem of the file itself."""
    path = _resolve(root, relpath)
    if path is None:
        return "outside_root", "the path leaves the root", None
    try:
        with open(path, "rb") as fh:
            data = fh.read(lim.max_bytes + 1)
    except OSError as exc:
        return "unreadable", exc.strerror or type(exc).__name__, None
    if len(data) > lim.max_bytes:
        return "too_large", f"more than LoadLimits.max_bytes ({lim.max_bytes}) bytes", None
    if hashlib.sha256(data).hexdigest() != image_id:
        return "changed", "the file bytes no longer match the index (SHA-256)", None
    try:
        return "ok", "", load_image(data, lim)
    except UnsupportedFormatError as exc:
        return "unsupported_format", str(exc), None
    except ImageTooLargeError as exc:
        return "too_large", str(exc), None
    except AIImageKitError as exc:
        return "decode_failed", str(exc), None


def _check_one(
    image_id: str,
    relpath: str,
    n_files: int,
    root: str,
    lim: LoadLimits,
    quality: QualityThresholds | None,
    on_decoded: DecodedHook | None = None,
) -> tuple[QAImage, int | None]:
    """Decode one image; returns the QAImage (without cluster/group) and its hash value."""
    base = QAImage(image_id=image_id, relpath=relpath, n_files=n_files, status="ok")
    status, detail, loaded = read_and_decode(root, relpath, image_id, lim)
    if loaded is None:
        return QAImage(image_id, relpath, n_files, status, _clip(detail)), None
    if on_decoded is not None:
        view = loaded.bgr.view()
        view.flags.writeable = False
        on_decoded(image_id, view)
    ph = perceptual_hash(loaded.bgr)
    width, height = loaded.size
    fields: dict[str, Any] = {
        "format": loaded.source_format,
        "mode": loaded.source_mode,
        "width": width,
        "height": height,
        "phash": ph.hex,
        "low_detail": ph.low_detail,
    }
    q = None
    if quality is not None and min(width, height) >= _MIN_QUALITY_SIDE:
        q = assess_quality(loaded.bgr, quality)
    if q is not None:
        fields.update(
            blur_score=_rounded(q.blur.score.value),
            blur_verdict=q.blur.verdict.value,
            exposure_mean_luma=_rounded(q.exposure.mean_luma, 4),
            exposure_status=q.exposure.status.value,
            exposure_verdict=q.exposure.verdict.value,
            glare_fraction=_rounded(q.glare.fraction.value),
            glare_verdict=q.glare.verdict.value,
            noise_sigma=_rounded(q.noise.sigma.value, 4),
            noise_verdict=q.noise.verdict.value,
        )
    out = QAImage(**{**base.to_dict(), **fields})
    return out, (None if ph.low_detail else ph.value)


# ---- grouping ---------------------------------------------------------------------------


class _Union:
    """Union-find over strings; the root of a set is its smallest member."""

    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            self.parent[hi] = lo


def _spread(sets: list[set[str]]) -> bool:
    """At least two members carry a value and the values are not all one and the same."""
    carrying = [s for s in sets if s]
    return len(carrying) >= 2 and len(set().union(*carrying)) >= 2


def _examples(files: list[ImageRecord], key: str, k: int) -> tuple[str, ...]:
    """Up to ``k`` relpaths: the first file of each ``key`` value, then the rest, sorted."""
    firsts: dict[str, str] = {}
    for r in sorted(files, key=lambda r: r.relpath):
        v = getattr(r, key)
        if v is not None and v not in firsts:
            firsts[v] = r.relpath
    chosen = [firsts[v] for v in sorted(firsts)]
    rest = sorted(r.relpath for r in files if r.relpath not in chosen)
    return tuple((chosen + rest)[:k])


def _stats(values: list[float], digits: int = 4) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": round(min(values), digits),
        "median": round(statistics.median(values), digits),
        "max": round(max(values), digits),
    }


def _class_stats(
    label: str | None, files: list[ImageRecord], images: dict[str, QAImage]
) -> ClassStats:
    decoded = [r for r in files if images[r.image_id or ""].usable]
    dec_images = [images[r.image_id or ""] for r in decoded]
    statuses = Counter(images[r.image_id or ""].status for r in files)
    counts = {
        "files": len(files),
        "decoded": len(decoded),
        "failed": sum(v for k, v in statuses.items() if k not in ("ok", "not_checked")),
        "not_checked": statuses.get("not_checked", 0),
        "unique_images": len({r.image_id for r in files}),
        "clusters": len({i.cluster_id for i in dec_images}),
        "no_split": sum(1 for r in files if r.split is None),
    }
    by_split = Counter(r.split for r in files if r.split is not None)
    widths = [float(i.width or 0) for i in dec_images]
    heights = [float(i.height or 0) for i in dec_images]
    size = {
        "width": _stats(widths, 1),
        "height": _stats(heights, 1),
        "aspect": _stats([w / h for w, h in zip(widths, heights, strict=True) if h]),
        "megapixels": _stats([w * h / 1e6 for w, h in zip(widths, heights, strict=True)], 6),
    }
    quality: dict[str, dict[str, Any]] = {}
    for check, number in QUALITY_CHECKS.items():
        verdicts = [getattr(i, f"{check}_verdict") for i in dec_images]
        values = [v for i in dec_images if (v := getattr(i, number)) is not None]
        entry: dict[str, Any] = {
            "measured": sum(1 for v in verdicts if v in ("pass", "fail")),
            "failed": sum(1 for v in verdicts if v == "fail"),
            "median": None if not values else round(statistics.median(values), 6),
        }
        if check == "exposure":
            st = Counter(i.exposure_status for i in dec_images if i.exposure_status)
            entry["statuses"] = {k: st[k] for k in sorted(st)}
        quality[check] = entry
    fmts = Counter(i.format for i in dec_images if i.format)
    modes = Counter(i.mode for i in dec_images if i.mode)
    return ClassStats(
        label=label,
        counts=counts,
        by_split={k: by_split[k] for k in sorted(by_split)},
        size=size,
        formats={k: fmts[k] for k in sorted(fmts)},
        modes={k: modes[k] for k in sorted(modes)},
        quality=quality,
    )


# ---- the check --------------------------------------------------------------------------


def check_dataset(
    index: DatasetIndex,
    root: str | os.PathLike[str],
    *,
    hamming_threshold: int = DEFAULT_HAMMING_THRESHOLD,
    quality: bool = True,
    quality_thresholds: QualityThresholds | None = None,
    limits: QALimits | None = None,
    load_limits: LoadLimits | None = None,
    on_decoded: DecodedHook | None = None,
) -> DatasetQA:
    """Check the images of ``index`` (files under ``root``, the folder it was built from).

    ``hamming_threshold``: two images whose 64-bit perceptual hashes differ in at most this
    many bits are near-duplicates (0-24, default 8). ``quality=False`` skips
    ``assess_quality`` (blur, exposure, glare, noise) and makes the check several times
    faster. ``load_limits``: pass the same ``LoadLimits`` as to ``index_dataset``.
    ``on_decoded``: an optional ``hook(image_id, bgr)`` called once for every image that
    decodes (status ``ok``), with the upright uint8 BGR pixels as a read-only array, so
    more can be computed from the same decode pass (for example a ``FeatureCollector``
    for ``build_records``). An exception it raises propagates.

    Bad arguments and a missing root raise ``InvalidParameterError``; everything wrong with
    one image is reported in its status.
    """
    if not isinstance(index, DatasetIndex):
        raise InvalidParameterError("index must be a DatasetIndex (see index_dataset)")
    if (
        not isinstance(hamming_threshold, int)
        or isinstance(hamming_threshold, bool)
        or not 0 <= hamming_threshold <= MAX_HAMMING_THRESHOLD
    ):
        raise InvalidParameterError(
            f"hamming_threshold must be an integer in [0, {MAX_HAMMING_THRESHOLD}], "
            f"got {hamming_threshold!r}"
        )
    qlim = limits or QALimits()
    llim = load_limits or LoadLimits()
    qthr = (quality_thresholds or QualityThresholds()) if quality else None
    root_real = os.path.realpath(os.fspath(root))
    if not os.path.isdir(root_real):
        raise InvalidParameterError(f"root is not a folder: {os.path.basename(root_real)!r}")

    usable = [r for r in index.records if r.ok and r.image_id is not None]
    files_by_id: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in usable:  # records are sorted by relpath, so the first file is the smallest
        files_by_id[r.image_id or ""].append(r)

    # 1. decode, hash, measure (one pass, in relpath order of each image's first file)
    images: dict[str, QAImage] = {}
    hashes: dict[str, int] = {}
    for n, (image_id, files) in enumerate(files_by_id.items()):
        if n >= qlim.max_images:
            images[image_id] = QAImage(
                image_id, files[0].relpath, len(files), "not_checked", "QALimits.max_images"
            )
            continue
        qa_image, value = _check_one(
            image_id, files[0].relpath, len(files), root_real, llim, qthr, on_decoded
        )
        images[image_id] = qa_image
        if value is not None:
            hashes[image_id] = value

    # 2. near-duplicate clusters over the distinct hash values
    ok_ids = sorted(i for i, im in images.items() if im.usable)
    clusters = _Union(ok_ids)
    values = sorted(set(hashes.values()))
    link = link_near(np.array(values, dtype=np.uint64), hamming_threshold, qlim.max_pair_checks)
    by_component: dict[int, list[str]] = defaultdict(list)
    position = {v: k for k, v in enumerate(values)}
    for image_id in sorted(hashes):
        by_component[link.component[position[hashes[image_id]]]].append(image_id)
    for members in by_component.values():
        for other in members[1:]:
            clusters.union(members[0], other)
    cluster_of = {i: clusters.find(i) for i in ok_ids}

    # 3. groups = clusters joined by a shared manifest group
    groups = _Union(ok_ids)
    for i in ok_ids:
        groups.union(i, cluster_of[i])
    declared_first: dict[str, str] = {}
    for r in usable:
        if r.group is not None and (r.image_id or "") in cluster_of:
            first = declared_first.setdefault(r.group, r.image_id or "")
            groups.union(first, r.image_id or "")
    group_of = {i: groups.find(i) for i in ok_ids}
    for i in ok_ids:
        ids = {"cluster_id": cluster_of[i], "group_id": group_of[i]}
        images[i] = QAImage(**{**images[i].to_dict(), **ids})

    # 4. leaks (per group) and label conflicts (per cluster)
    ok_files = [r for r in usable if (r.image_id or "") in group_of]
    files_of_group: dict[str, list[ImageRecord]] = defaultdict(list)
    files_of_cluster: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in ok_files:
        files_of_group[group_of[r.image_id or ""]].append(r)
        files_of_cluster[cluster_of[r.image_id or ""]].append(r)

    def values_by(files: list[ImageRecord], key: str, attr: str) -> list[set[str]]:
        acc: dict[str, set[str]] = defaultdict(set)
        for r in files:
            v = getattr(r, attr)
            acc[getattr(r, key) if key != "cluster" else cluster_of[r.image_id or ""]].update(
                () if v is None else (v,)
            )
        return list(acc.values())

    leaks: list[LeakGroup] = []
    for gid, files in files_of_group.items():
        by_split = Counter(r.split for r in files if r.split is not None)
        if len(by_split) < 2:
            continue
        links = []
        per_cluster = values_by(files, "cluster", "split")
        if _spread(per_cluster):
            links.append("declared")
        if any(len(s) > 1 for s in values_by(files, "image_id", "split")):
            links.append("exact")
        by_cluster: dict[str, list[ImageRecord]] = defaultdict(list)
        for r in files:
            by_cluster[cluster_of[r.image_id or ""]].append(r)
        if any(_spread(values_by(m, "image_id", "split")) for m in by_cluster.values()):
            links.append("near")
        leaks.append(
            LeakGroup(
                group_id=gid,
                links=tuple(sorted(links)),
                n_files=len(files),
                n_images=len({r.image_id for r in files}),
                by_split={k: by_split[k] for k in sorted(by_split)},
                examples=_examples(files, "split", qlim.max_examples),
            )
        )
    conflicts: list[LabelConflict] = []
    for cid, files in files_of_cluster.items():
        by_label = Counter(r.label for r in files if r.label is not None)
        if len(by_label) < 2:
            continue
        links = []
        if any(len(s) > 1 for s in values_by(files, "image_id", "label")):
            links.append("exact")
        if _spread(values_by(files, "image_id", "label")):
            links.append("near")
        conflicts.append(
            LabelConflict(
                cluster_id=cid,
                links=tuple(sorted(links)),
                n_files=len(files),
                n_images=len({r.image_id for r in files}),
                by_label={k: by_label[k] for k in sorted(by_label)},
                examples=_examples(files, "label", qlim.max_examples),
            )
        )
    leaks.sort(key=lambda g: (-g.n_files, g.group_id))
    conflicts.sort(key=lambda c: (-c.n_files, c.cluster_id))

    # 5. per-label numbers (files without a label form the class ``None``)
    files_of_label: dict[str | None, list[ImageRecord]] = defaultdict(list)
    for r in usable:
        files_of_label[r.label].append(r)
    order = sorted(files_of_label, key=lambda k: (k is None, k or ""))
    classes = tuple(_class_stats(k, files_of_label[k], images) for k in order)

    reached = []
    if any(im.status == "not_checked" for im in images.values()):
        reached.append("max_images")
    if not link.complete:
        reached.append("max_pair_checks")
    if len(leaks) > qlim.max_listed or len(conflicts) > qlim.max_listed:
        reached.append("max_listed")
    settings: dict[str, Any] = {
        "hamming_threshold": hamming_threshold,
        "quality": quality,
        "quality_thresholds": asdict(qthr) if qthr is not None else None,
        "limits": asdict(qlim),
        "load_limits": {
            "max_bytes": llim.max_bytes,
            "max_width": llim.max_width,
            "max_height": llim.max_height,
            "max_pixels": llim.max_pixels,
            "max_frames": llim.max_frames,
            "allowed_formats": sorted(llim.allowed_formats),
        },
        "created_by": f"aiimagekit {__version__}",
    }
    return DatasetQA(
        images=tuple(sorted(images.values(), key=lambda i: (i.relpath, i.image_id))),
        classes=classes,
        leaks=tuple(leaks[: qlim.max_listed]),
        label_conflicts=tuple(conflicts[: qlim.max_listed]),
        index_fingerprint=index_fingerprint(index),
        index_files=len(index.records),
        index_not_usable=len(index.records) - len(usable),
        index_truncated=index.truncated,
        hamming_threshold=hamming_threshold,
        near_duplicates_complete=link.complete,
        pair_checks=link.pair_checks,
        method=link.method,
        leaks_total=len(leaks),
        label_conflicts_total=len(conflicts),
        limits_reached=tuple(reached),
        labelled=index.label_source != "none" and any(r.label for r in usable),
        split=any(r.split for r in usable),
        settings=settings,
    )
