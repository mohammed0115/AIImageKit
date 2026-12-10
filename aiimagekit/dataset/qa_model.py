"""The ``DatasetQA`` result of ``check_dataset`` (schema ``aiimagekit.dataset_qa``).

Plain data, like ``DatasetIndex``: it refers to the index's records by ``image_id`` (one
``QAImage`` per distinct image, however many files carry it) and stores no absolute paths,
times or user names. Sorted keys and fixed orders make the output byte-identical for the
same index and files.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .._version import __version__
from ..core.exceptions import InvalidParameterError
from .model import FEW_IMAGES_PER_LABEL, IMBALANCE_RATIO, Caveat

QA_SCHEMA_ID = "aiimagekit.dataset_qa"
QA_SCHEMA_VERSION = "1.0.0"

#: Status of one distinct image after decoding. ``ok``: decoded within the load limits, hash
#: and quality computed. ``changed``: the bytes on disk no longer have the index's SHA-256.
#: ``not_checked``: ``QALimits.max_images`` was reached first.
QA_STATUSES: tuple[str, ...] = (
    "ok",
    "decode_failed",
    "too_large",
    "unsupported_format",
    "unreadable",
    "changed",
    "outside_root",
    "not_checked",
)

#: Column order of ``QAImage.to_dict`` (and of the ``image`` lines of ``to_jsonl``).
QA_IMAGE_FIELDS: tuple[str, ...] = (
    "image_id",
    "relpath",
    "n_files",
    "status",
    "detail",
    "format",
    "mode",
    "width",
    "height",
    "phash",
    "low_detail",
    "cluster_id",
    "group_id",
    "blur_score",
    "blur_verdict",
    "exposure_mean_luma",
    "exposure_status",
    "exposure_verdict",
    "glare_fraction",
    "glare_verdict",
    "noise_sigma",
    "noise_verdict",
)

#: Kinds of link that can join images into one group (see ``LeakGroup.links``).
LINKS: tuple[str, ...] = ("declared", "exact", "near")
#: Quality checks summarised per label, with the number each one reports.
QUALITY_CHECKS: dict[str, str] = {
    "blur": "blur_score",
    "exposure": "exposure_mean_luma",
    "glare": "glare_fraction",
    "noise": "noise_sigma",
}
#: Codes of ``DatasetQA.limits_reached``.
LIMIT_CODES: dict[str, str] = {
    "max_images": "QALimits.max_images reached: later images were not decoded (not_checked)",
    "max_pair_checks": "QALimits.max_pair_checks reached: the near-duplicate search stopped",
    "max_listed": "QALimits.max_listed reached: not every leak or label conflict is listed",
}

#: Per-label median pixel counts differing by this factor or more are named in the caveats.
SIZE_RATIO = 2.0
#: A quality check whose failure share differs by this much (absolute) between labels is
#: named in the caveats.
QUALITY_SHARE_GAP = 0.25


@dataclass(frozen=True)
class QAImage:
    """One distinct image (one ``image_id``). ``relpath`` is the first of its files (the one
    decoded); ``n_files`` how many index records carry the id. ``width``/``height`` are of
    the decoded, upright image. ``cluster_id``: the smallest ``image_id`` among the images
    joined by identical bytes or the perceptual hash; ``group_id``: the same after also
    joining images that share a manifest ``group``. Both are ``None`` unless ``status`` is
    ``ok``. Quality fields are ``None`` when quality was not computed."""

    image_id: str
    relpath: str
    n_files: int
    status: str
    detail: str = ""
    format: str | None = None
    mode: str | None = None
    width: int | None = None
    height: int | None = None
    phash: str | None = None
    low_detail: bool | None = None
    cluster_id: str | None = None
    group_id: str | None = None
    blur_score: float | None = None
    blur_verdict: str | None = None
    exposure_mean_luma: float | None = None
    exposure_status: str | None = None
    exposure_verdict: str | None = None
    glare_fraction: float | None = None
    glare_verdict: str | None = None
    noise_sigma: float | None = None
    noise_verdict: str | None = None

    @property
    def usable(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in QA_IMAGE_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QAImage:
        def num(name: str) -> float | None:
            v = data.get(name)
            return None if v is None else float(v)

        def whole(name: str) -> int | None:
            v = data.get(name)
            return None if v is None else int(v)

        def text(name: str) -> str | None:
            v = data.get(name)
            return None if v is None else str(v)

        low = data.get("low_detail")
        return cls(
            image_id=str(data["image_id"]),
            relpath=str(data["relpath"]),
            n_files=int(data["n_files"]),
            status=str(data["status"]),
            detail=str(data.get("detail") or ""),
            format=text("format"),
            mode=text("mode"),
            width=whole("width"),
            height=whole("height"),
            phash=text("phash"),
            low_detail=None if low is None else bool(low),
            cluster_id=text("cluster_id"),
            group_id=text("group_id"),
            blur_score=num("blur_score"),
            blur_verdict=text("blur_verdict"),
            exposure_mean_luma=num("exposure_mean_luma"),
            exposure_status=text("exposure_status"),
            exposure_verdict=text("exposure_verdict"),
            glare_fraction=num("glare_fraction"),
            glare_verdict=text("glare_verdict"),
            noise_sigma=num("noise_sigma"),
            noise_verdict=text("noise_verdict"),
        )


@dataclass(frozen=True)
class LeakGroup:
    """A group whose files sit in more than one split. ``links`` says what joins them:
    ``exact`` (one image_id in several splits), ``near`` (perceptually close images in
    different splits), ``declared`` (a shared manifest ``group``). ``examples``: up to
    ``QALimits.max_examples`` relpaths, one per split first."""

    group_id: str
    links: tuple[str, ...]
    n_files: int
    n_images: int
    by_split: dict[str, int] = field(hash=False)
    examples: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "links": list(self.links),
            "n_files": self.n_files,
            "n_images": self.n_images,
            "by_split": dict(self.by_split),
            "examples": list(self.examples),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeakGroup:
        return cls(
            group_id=str(data["group_id"]),
            links=tuple(str(x) for x in data["links"]),
            n_files=int(data["n_files"]),
            n_images=int(data["n_images"]),
            by_split={str(k): int(v) for k, v in data["by_split"].items()},
            examples=tuple(str(x) for x in data["examples"]),
        )


@dataclass(frozen=True)
class LabelConflict:
    """A cluster (identical or perceptually close images) whose files carry more than one
    label. ``links``: ``exact`` (one image_id with several labels) and/or ``near``."""

    cluster_id: str
    links: tuple[str, ...]
    n_files: int
    n_images: int
    by_label: dict[str, int] = field(hash=False)
    examples: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "links": list(self.links),
            "n_files": self.n_files,
            "n_images": self.n_images,
            "by_label": dict(self.by_label),
            "examples": list(self.examples),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LabelConflict:
        return cls(
            cluster_id=str(data["cluster_id"]),
            links=tuple(str(x) for x in data["links"]),
            n_files=int(data["n_files"]),
            n_images=int(data["n_images"]),
            by_label={str(k): int(v) for k, v in data["by_label"].items()},
            examples=tuple(str(x) for x in data["examples"]),
        )


@dataclass(frozen=True)
class ClassStats:
    """Numbers for one label (``label`` ``None``: the files without a label).

    ``counts``: ``files`` (usable index records), ``decoded``, ``failed`` (could not be
    decoded), ``not_checked``, ``unique_images``, ``clusters`` (distinct clusters among the
    decoded files: the count after merging duplicates), ``no_split``. ``by_split``: files per
    split. ``size``: ``width``, ``height``, ``aspect`` (width / height) and ``megapixels``,
    each ``{"min", "median", "max"}`` over decoded files. ``formats`` / ``modes``: decoded
    files per source format / mode. ``quality``: per check, ``measured`` and ``failed`` file
    counts under the thresholds used and the ``median`` of its number (``QUALITY_CHECKS``);
    exposure adds ``statuses``."""

    label: str | None
    counts: dict[str, int] = field(hash=False)
    by_split: dict[str, int] = field(hash=False)
    size: dict[str, dict[str, float | None]] = field(hash=False)
    formats: dict[str, int] = field(hash=False)
    modes: dict[str, int] = field(hash=False)
    quality: dict[str, dict[str, Any]] = field(hash=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "counts": dict(self.counts),
            "by_split": dict(self.by_split),
            "size": {k: dict(v) for k, v in self.size.items()},
            "formats": dict(self.formats),
            "modes": dict(self.modes),
            "quality": {k: dict(v) for k, v in self.quality.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClassStats:
        label = data.get("label")
        return cls(
            label=None if label is None else str(label),
            counts={str(k): int(v) for k, v in data["counts"].items()},
            by_split={str(k): int(v) for k, v in data["by_split"].items()},
            size={
                str(k): {str(a): (None if b is None else float(b)) for a, b in v.items()}
                for k, v in data["size"].items()
            },
            formats={str(k): int(v) for k, v in data["formats"].items()},
            modes={str(k): int(v) for k, v in data["modes"].items()},
            quality={str(k): dict(v) for k, v in data["quality"].items()},
        )

    def fail_share(self, check: str) -> float | None:
        q = self.quality.get(check) or {}
        measured = int(q.get("measured") or 0)
        return None if not measured else int(q.get("failed") or 0) / measured


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return {k: counter[k] for k in sorted(counter)}


def _label_text(label: str | None) -> str:
    return "(no label)" if label is None else repr(label)


@dataclass(frozen=True)
class DatasetQA:
    """The result of ``check_dataset``: per-image decode status, perceptual hash, clusters
    and groups, plus dataset-level findings (leaks between splits, label conflicts, per-label
    numbers). ``index_fingerprint`` ties it to the ``DatasetIndex`` it was built on (see
    ``index_fingerprint()``); ``images`` refer to the index records by ``image_id``.
    ``leaks_total`` / ``label_conflicts_total`` count everything found, also when the lists
    stop at ``QALimits.max_listed``."""

    images: tuple[QAImage, ...]
    classes: tuple[ClassStats, ...]
    leaks: tuple[LeakGroup, ...]
    label_conflicts: tuple[LabelConflict, ...]
    index_fingerprint: str
    index_files: int
    index_not_usable: int
    index_truncated: bool
    hamming_threshold: int
    near_duplicates_complete: bool
    pair_checks: int
    method: str
    leaks_total: int = 0
    label_conflicts_total: int = 0
    limits_reached: tuple[str, ...] = ()
    labelled: bool = False
    split: bool = False
    settings: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    schema_version: str = QA_SCHEMA_VERSION

    # ---- views ---------------------------------------------------------------------------

    @property
    def truncated(self) -> bool:
        return bool(self.limits_reached)

    @property
    def usable_images(self) -> tuple[QAImage, ...]:
        return tuple(i for i in self.images if i.usable)

    def image(self, image_id: str) -> QAImage | None:
        for i in self.images:
            if i.image_id == image_id:
                return i
        return None

    def counts_by_status(self) -> dict[str, int]:
        return _sorted_counts(Counter(i.status for i in self.images))

    def counts_by_format(self) -> dict[str, int]:
        return _sorted_counts(Counter(i.format for i in self.usable_images if i.format))

    def counts_by_mode(self) -> dict[str, int]:
        return _sorted_counts(Counter(i.mode for i in self.usable_images if i.mode))

    def clusters(self) -> dict[str, tuple[str, ...]]:
        """cluster_id -> image_ids, for clusters of more than one distinct image."""
        out: dict[str, list[str]] = {}
        for i in self.usable_images:
            if i.cluster_id is not None:
                out.setdefault(i.cluster_id, []).append(i.image_id)
        return {k: tuple(sorted(v)) for k, v in sorted(out.items()) if len(v) > 1}

    def groups(self) -> dict[str, tuple[str, ...]]:
        """group_id -> image_ids, for groups of more than one distinct image."""
        out: dict[str, list[str]] = {}
        for i in self.usable_images:
            if i.group_id is not None:
                out.setdefault(i.group_id, []).append(i.image_id)
        return {k: tuple(sorted(v)) for k, v in sorted(out.items()) if len(v) > 1}

    def group_ids(self, index: Any) -> dict[str, str | None]:
        """relpath -> group_id for every record of ``index`` (a ``DatasetIndex``); ``None``
        for files that are not usable. Use it as the group column of a split."""
        by_id = {i.image_id: i.group_id for i in self.images}
        return {r.relpath: by_id.get(r.image_id) if r.ok else None for r in index.records}

    def exact_duplicate_images(self) -> int:
        """Distinct usable images carried by more than one file."""
        return sum(1 for i in self.usable_images if i.n_files > 1)

    def balance(self) -> dict[str, Any]:
        """Decoded files per label, the largest / smallest ratio and the smallest labels."""
        counts = {c.label: c.counts.get("decoded", 0) for c in self.classes if c.label is not None}
        out: dict[str, Any] = {"by_label": {k: counts[k] for k in sorted(counts)}}
        nonzero = [v for v in counts.values() if v > 0]
        out["imbalance_ratio"] = round(max(nonzero) / min(nonzero), 4) if len(nonzero) > 1 else None
        ranked = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
        out["smallest"] = [{"label": k, "decoded": v} for k, v in ranked[:3]]
        top = sorted(ranked, key=lambda kv: (-kv[1], kv[0]))[:3]
        out["largest"] = [{"label": k, "decoded": v} for k, v in top]
        return out

    # ---- plain language ------------------------------------------------------------------

    def caveats(self) -> tuple[Caveat, ...]:
        """Remarks about the dataset as a whole, most important first."""
        out: list[Caveat] = []
        if self.index_truncated:
            out.append(
                Caveat(
                    "qa.index_truncated",
                    "The index was INCOMPLETE (a walk limit was reached): so is this check.",
                )
            )
        for code in self.limits_reached:
            out.append(Caveat(f"qa.{code}", LIMIT_CODES[code] + "."))
        if not self.images:
            out.append(Caveat("qa.no_images", "The index has no usable image to check."))
        bad = Counter(i.status for i in self.images if i.status not in ("ok", "not_checked"))
        if bad:
            listed = ", ".join(f"{k} {v}" for k, v in sorted(bad.items()))
            out.append(
                Caveat(
                    "qa.decode_problems",
                    f"{sum(bad.values())} image(s) indexed as ok cannot be used after "
                    f"decoding ({listed}).",
                )
            )
        if self.leaks_total:
            kinds = Counter(k for g in self.leaks for k in g.links)
            listed = ", ".join(f"{k} {kinds[k]}" for k in LINKS if kinds[k])
            out.append(
                Caveat(
                    "qa.split_leakage",
                    f"{self.leaks_total} group(s) of identical or near-identical images sit in "
                    f"more than one split (links: {listed}): scores measured on the "
                    "evaluation split look better than they are.",
                )
            )
        if self.label_conflicts_total:
            out.append(
                Caveat(
                    "qa.label_conflicts",
                    f"{self.label_conflicts_total} cluster(s) of identical or near-identical "
                    "images carry more than one label: at least one label is wrong, or the "
                    "labels depend on something the pixels do not show.",
                )
            )
        dups = self.exact_duplicate_images()
        if dups:
            out.append(
                Caveat(
                    "qa.exact_duplicates",
                    f"{dups} image(s) are stored in more than one file (identical bytes).",
                )
            )
        clusters = self.clusters()
        if clusters:
            n = sum(len(v) for v in clusters.values())
            out.append(
                Caveat(
                    "qa.near_duplicates",
                    f"{len(clusters)} cluster(s) join {n} distinct images whose perceptual "
                    f"hashes are within {self.hamming_threshold} bits (re-saved, resized or "
                    "lightly edited copies, or very similar shots).",
                )
            )
        low = sum(1 for i in self.usable_images if i.low_detail)
        if low:
            out.append(
                Caveat(
                    "qa.low_detail",
                    f"{low} image(s) are nearly uniform: the perceptual hash cannot compare "
                    "them, so only identical files are found among them.",
                )
            )
        labelled = [c for c in self.classes if c.label is not None]
        if self.labelled:
            few = [
                f"{c.label} ({c.counts.get('decoded', 0)})"
                for c in labelled
                if c.counts.get("decoded", 0) < FEW_IMAGES_PER_LABEL
            ]
            if few:
                out.append(
                    Caveat(
                        "qa.few_images_per_label",
                        f"Labels with fewer than {FEW_IMAGES_PER_LABEL} decoded images: "
                        + ", ".join(few)
                        + ".",
                    )
                )
            bal = self.balance()
            ratio = bal["imbalance_ratio"]
            if ratio is not None and ratio >= IMBALANCE_RATIO:
                big, small = bal["largest"][0], bal["smallest"][0]
                out.append(
                    Caveat(
                        "qa.label_imbalance",
                        f"The largest label has {ratio:.1f}x as many decoded images as the "
                        f"smallest ({big['label']} {big['decoded']} vs {small['label']} "
                        f"{small['decoded']}).",
                    )
                )
            shrunk = [
                f"{c.label} ({c.counts.get('decoded', 0)} -> {c.counts.get('clusters', 0)})"
                for c in labelled
                if c.counts.get("clusters", 0) < c.counts.get("decoded", 0)
            ]
            if shrunk:
                out.append(
                    Caveat(
                        "qa.duplicates_inflate_labels",
                        "After merging duplicates, these labels have fewer distinct images: "
                        + ", ".join(shrunk)
                        + ".",
                    )
                )
            med = {
                c.label: c.size.get("megapixels", {}).get("median")
                for c in labelled
                if c.size.get("megapixels", {}).get("median")
            }
            if len(med) > 1:
                lo_label = min(med, key=lambda k: (med[k] or 0.0, k))
                hi_label = max(med, key=lambda k: (med[k] or 0.0, k))
                lo, hi = med[lo_label] or 0.0, med[hi_label] or 0.0
                if lo > 0 and hi / lo >= SIZE_RATIO:
                    out.append(
                        Caveat(
                            "qa.size_differs_by_label",
                            f"Median image size differs between labels by {hi / lo:.1f}x "
                            f"({hi_label} {hi:.3g} MP vs {lo_label} {lo:.3g} MP): a model can "
                            "learn the size instead of the content.",
                        )
                    )
            dominant = {
                c.label: max(c.formats, key=lambda k: (c.formats[k], k))
                for c in labelled
                if c.formats
            }
            if len(set(dominant.values())) > 1:
                listed = ", ".join(f"{k} mostly {v}" for k, v in sorted(dominant.items()))
                out.append(
                    Caveat(
                        "qa.format_differs_by_label",
                        f"The main file format differs between labels ({listed}): "
                        "compression artefacts can become a shortcut.",
                    )
                )
            for check in QUALITY_CHECKS:
                shares = {c.label: s for c in labelled if (s := c.fail_share(check)) is not None}
                if len(shares) > 1:
                    hi_l = max(shares, key=lambda k: (shares[k], k))
                    lo_l = min(shares, key=lambda k: (shares[k], k))
                    if shares[hi_l] - shares[lo_l] >= QUALITY_SHARE_GAP:
                        out.append(
                            Caveat(
                                f"qa.{check}_differs_by_label",
                                f"The {check} check fails for {shares[hi_l]:.0%} of {hi_l} "
                                f"but {shares[lo_l]:.0%} of {lo_l}: image quality can become "
                                "a shortcut a model learns instead of the content.",
                            )
                        )
        failing = sum(
            1
            for i in self.usable_images
            if "fail" in (i.blur_verdict, i.exposure_verdict, i.glare_verdict)
        )
        if failing:
            out.append(
                Caveat(
                    "qa.quality_failures",
                    f"{failing} decoded image(s) fail the blur, exposure or glare check under "
                    "the thresholds used (see the per-label quality numbers).",
                )
            )
        formats = self.counts_by_format()
        if len(formats) > 1:
            out.append(
                Caveat(
                    "qa.mixed_formats",
                    "Mixed source formats ("
                    + ", ".join(f"{k} {v}" for k, v in formats.items())
                    + ").",
                )
            )
        modes = self.counts_by_mode()
        if len(modes) > 1:
            out.append(
                Caveat(
                    "qa.mixed_modes",
                    "Mixed source pixel modes ("
                    + ", ".join(f"{k} {v}" for k, v in modes.items())
                    + "): decoding gives 8-bit BGR for all of them.",
                )
            )
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        """Suggested actions (plain language, derived from the caveats)."""
        codes = {c.code for c in self.caveats()}
        steps: list[str] = []
        if codes & {"qa.index_truncated", "qa.max_images", "qa.max_pair_checks"}:
            steps.append("Raise the limit that was reached (IndexLimits / QALimits) and re-run.")
        if "qa.decode_problems" in codes:
            steps.append(
                "Re-export or remove the images whose status is not 'ok' (decode_failed, "
                "changed, ...), then index again."
            )
        if self.usable_images:
            steps.append(
                "Use group_id as the group column when splitting or cross-validating, so "
                "identical and near-identical images never straddle folds."
            )
        if "qa.split_leakage" in codes:
            steps.append(
                "Move each group listed under leaks into a single split (or re-split by "
                "group_id) and measure again: scores from the current split are optimistic."
            )
        if "qa.label_conflicts" in codes:
            steps.append(
                "Review the clusters under label_conflicts: correct the wrong labels or "
                "remove the ambiguous images."
            )
        if codes & {"qa.exact_duplicates", "qa.near_duplicates"}:
            steps.append(
                "Look at the clusters (DatasetQA.clusters()): keep one image per cluster if "
                "the copies add nothing; near-duplicate clusters are candidates, not proof."
            )
        if codes & {"qa.label_imbalance", "qa.few_images_per_label"}:
            steps.append(
                "Split with stratification by label, report per-label metrics, and collect "
                "more images for the smallest labels (or weight them)."
            )
        if any(c.endswith("_differs_by_label") for c in codes):
            steps.append(
                "Make the labels look alike apart from their content: resize to one size, "
                "convert to one format, and check that quality does not depend on the label."
            )
        if "qa.quality_failures" in codes:
            steps.append(
                "Look at the images failing a quality check (blur_verdict, exposure_verdict, "
                "glare_verdict): retake, remove or keep them on purpose."
            )
        return tuple(steps)

    def summary(self) -> str:
        """A few plain-language lines: what was checked, found, and what to do next."""
        usable = self.usable_images
        lines = [
            f"Dataset QA ({QA_SCHEMA_ID} {self.schema_version})",
            f"Index: {self.index_files} file(s), {self.index_not_usable} not usable in the "
            f"index; {len(self.images)} distinct image(s) checked, {len(usable)} decoded.",
        ]
        statuses = {k: v for k, v in self.counts_by_status().items() if k != "ok"}
        if statuses:
            lines.append("Not decoded: " + ", ".join(f"{k} {v}" for k, v in statuses.items()))
        clusters, groups = self.clusters(), self.groups()
        n_groups = len({i.group_id for i in usable})
        lines.append(
            f"Duplicates: {self.exact_duplicate_images()} image(s) in more than one file; "
            f"{len(clusters)} near-duplicate cluster(s) (Hamming <= {self.hamming_threshold} "
            f"of 64 bits, {self.method}, {self.pair_checks} comparisons"
            + ("" if self.near_duplicates_complete else ", INCOMPLETE")
            + f"); {n_groups} group(s), {len(groups)} with more than one image."
        )
        lines.append(
            f"Leakage between splits: {self.leaks_total} group(s)"
            + ("" if self.split else " (no splits in the index)")
        )
        lines.append(
            f"Label conflicts: {self.label_conflicts_total} cluster(s)"
            + ("" if self.labelled else " (no labels in the index)")
        )
        if self.labelled:
            bal = self.balance()
            shown = ", ".join(f"{k} {v}" for k, v in bal["by_label"].items())
            ratio = bal["imbalance_ratio"]
            lines.append(
                f"Labels (decoded): {shown}"
                + ("" if ratio is None else f"; largest / smallest {ratio:.2f}")
            )
        for c in self.classes:
            mp = c.size.get("megapixels", {})
            asp = c.size.get("aspect", {})
            if not c.counts.get("decoded"):
                continue
            q = []
            for check in QUALITY_CHECKS:
                share = c.fail_share(check)
                if share is not None:
                    q.append(f"{check} fail {share:.0%}")
            lines.append(
                f"  {_label_text(c.label)}: {c.counts.get('decoded', 0)} decoded, "
                f"{c.counts.get('clusters', 0)} distinct; "
                f"median {mp.get('median')} MP, aspect {asp.get('min')}-{asp.get('max')}"
                + (f"; {', '.join(q)}" if q else "")
            )
        formats = self.counts_by_format()
        if formats:
            lines.append("Formats: " + ", ".join(f"{k} {v}" for k, v in formats.items()))
        caveats = self.caveats()
        if caveats:
            lines.append("Caveats:")
            lines += [f"  - {c.message}" for c in caveats]
        steps = self.next_steps()
        if steps:
            lines.append("Next steps:")
            lines += [f"  - {s}" for s in steps]
        return "\n".join(lines)

    # ---- serialisation -------------------------------------------------------------------

    def _header(self) -> dict[str, Any]:
        return {
            "schema": QA_SCHEMA_ID,
            "schema_version": self.schema_version,
            "library_version": __version__,
            "index_fingerprint": self.index_fingerprint,
            "index_files": self.index_files,
            "index_not_usable": self.index_not_usable,
            "index_truncated": self.index_truncated,
            "labelled": self.labelled,
            "split": self.split,
            "hamming_threshold": self.hamming_threshold,
            "near_duplicates_complete": self.near_duplicates_complete,
            "pair_checks": self.pair_checks,
            "method": self.method,
            "leaks_total": self.leaks_total,
            "label_conflicts_total": self.label_conflicts_total,
            "limits_reached": list(self.limits_reached),
            "settings": self.settings,
            "counts": {
                "images": len(self.images),
                "usable": len(self.usable_images),
                "by_status": self.counts_by_status(),
                "by_format": self.counts_by_format(),
                "by_mode": self.counts_by_mode(),
                "exact_duplicate_images": self.exact_duplicate_images(),
                "near_duplicate_clusters": len(self.clusters()),
                "groups": len({i.group_id for i in self.usable_images}),
            },
            "balance": self.balance(),
            "caveats": [c.to_dict() for c in self.caveats()],
            "next_steps": list(self.next_steps()),
        }

    def to_dict(self) -> dict[str, Any]:
        """Everything as one JSON-serialisable dict (schema ``aiimagekit.dataset_qa``)."""
        out = self._header()
        out["images"] = [i.to_dict() for i in self.images]
        out["classes"] = [c.to_dict() for c in self.classes]
        out["leaks"] = [g.to_dict() for g in self.leaks]
        out["label_conflicts"] = [c.to_dict() for c in self.label_conflicts]
        return out

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False
        )

    def to_jsonl(self, path: str | os.PathLike[str]) -> None:
        """A header line, then one line per image, label, leak and label conflict, each with
        ``"type"`` (``header``, ``image``, ``class``, ``leak``, ``label_conflict``)."""
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_line({"type": "header", **self._header()}))
            for i in self.images:
                fh.write(_line({"type": "image", **i.to_dict()}))
            for c in self.classes:
                fh.write(_line({"type": "class", **c.to_dict()}))
            for g in self.leaks:
                fh.write(_line({"type": "leak", **g.to_dict()}))
            for x in self.label_conflicts:
                fh.write(_line({"type": "label_conflict", **x.to_dict()}))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetQA:
        """Rebuild from ``to_dict()`` output (``InvalidParameterError`` if not valid, see
        ``validate_qa``). Derived parts (counts, balance, caveats, next steps) are recomputed."""
        from .qa_schema import validate_qa

        errors = validate_qa(data)
        if errors:
            raise InvalidParameterError("not a valid dataset QA: " + "; ".join(errors[:5]))
        return cls(
            images=tuple(QAImage.from_dict(x) for x in data["images"]),
            classes=tuple(ClassStats.from_dict(x) for x in data["classes"]),
            leaks=tuple(LeakGroup.from_dict(x) for x in data["leaks"]),
            label_conflicts=tuple(LabelConflict.from_dict(x) for x in data["label_conflicts"]),
            index_fingerprint=str(data["index_fingerprint"]),
            index_files=int(data["index_files"]),
            index_not_usable=int(data["index_not_usable"]),
            index_truncated=bool(data["index_truncated"]),
            hamming_threshold=int(data["hamming_threshold"]),
            near_duplicates_complete=bool(data["near_duplicates_complete"]),
            pair_checks=int(data["pair_checks"]),
            method=str(data["method"]),
            leaks_total=int(data["leaks_total"]),
            label_conflicts_total=int(data["label_conflicts_total"]),
            limits_reached=tuple(str(x) for x in data["limits_reached"]),
            labelled=bool(data["labelled"]),
            split=bool(data["split"]),
            settings=dict(data.get("settings") or {}),
            schema_version=str(data["schema_version"]),
        )

    @classmethod
    def from_jsonl(cls, path: str | os.PathLike[str]) -> DatasetQA:
        """Read a file written by ``to_jsonl``."""
        header: dict[str, Any] | None = None
        parts: dict[str, list[dict[str, Any]]] = {
            "image": [],
            "class": [],
            "leak": [],
            "label_conflict": [],
        }
        with open(path, encoding="utf-8") as fh:
            for no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise InvalidParameterError(f"line {no}: not JSON ({exc.msg})") from exc
                kind = obj.pop("type", None) if isinstance(obj, dict) else None
                if no == 1 and kind != "header":
                    raise InvalidParameterError("line 1 must be the header (type 'header')")
                if kind == "header" and header is None:
                    header = obj
                elif kind in parts:
                    parts[kind].append(obj)
                else:
                    raise InvalidParameterError(f"line {no}: unexpected line type {kind!r}")
        if header is None:
            raise InvalidParameterError("empty file: no header line")
        return cls.from_dict(
            {
                **header,
                "images": parts["image"],
                "classes": parts["class"],
                "leaks": parts["leak"],
                "label_conflicts": parts["label_conflict"],
            }
        )


def _line(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
