"""Records, problems and the ``DatasetIndex`` result (schema ``aiimagekit.dataset_index``).

Everything here is plain data: no file is opened except by the explicit ``to_*`` /
``from_jsonl`` calls. Output is deterministic: records are sorted by ``relpath``, problems
by ``(relpath, code)``, JSON keys are sorted, and nothing machine-specific (absolute paths,
times, user names) is stored.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .._version import __version__
from ..core.exceptions import InvalidParameterError
from ._csv import escape_text

SCHEMA_ID = "aiimagekit.dataset_index"
SCHEMA_VERSION = "1.0.0"

#: Status of one record: ``ok`` means the file is an allowed image format whose header was
#: read within the load limits (pixel data is not decoded at this stage).
STATUSES: tuple[str, ...] = (
    "ok",
    "empty",
    "unreadable",
    "unrecognised",
    "unsupported_format",
    "too_large",
    "bad_header",
)

#: Problem code -> (severity, meaning). Codes are stable; new codes are a MINOR schema bump.
PROBLEM_CODES: dict[str, tuple[str, str]] = {
    "file.empty": ("error", "the file has 0 bytes"),
    "file.unreadable": ("error", "the file could not be read (permissions, I/O error)"),
    "file.unrecognised": ("error", "the bytes are not an image format the library recognises"),
    "file.unsupported_format": ("error", "a recognised format that is not allowed or supported"),
    "file.too_large": ("error", "bytes, width, height or pixel count exceed the load limits"),
    "file.bad_header": ("error", "the image header cannot be parsed"),
    "file.extension_mismatch": ("warning", "the file extension does not match its content"),
    "file.unlabelled": ("warning", "an image without a label in a labelled layout"),
    "walk.symlink_skipped": ("info", "a symbolic link was not followed (follow_symlinks=False)"),
    "walk.symlink_outside_root": ("warning", "a symbolic link points outside the root"),
    "walk.symlink_loop": ("info", "a linked folder was already visited"),
    "walk.too_deep": ("warning", "a folder deeper than IndexLimits.max_depth was not entered"),
    "walk.unreadable_dir": ("warning", "a folder could not be listed"),
    "walk.max_files": ("error", "IndexLimits.max_files reached: the walk stopped"),
    "walk.max_entries": ("error", "IndexLimits.max_entries reached: the walk stopped"),
    "manifest.bad_row": ("error", "a manifest row without a usable path"),
    "manifest.missing_file": ("error", "a manifest row points to a file that does not exist"),
    "manifest.outside_root": ("error", "a manifest row points outside the root"),
    "manifest.symlink_skipped": ("warning", "a manifest path goes through a symbolic link"),
    "manifest.duplicate_path": ("warning", "the same path is listed more than once"),
    "manifest.unknown_split": ("warning", "a split value that is not train/val/test or an alias"),
    "manifest.max_rows": ("error", "IndexLimits.max_manifest_rows reached: rows ignored"),
    "manifest.unlisted_file": ("info", "an image under the root that the manifest does not list"),
}
SEVERITIES: tuple[str, ...] = ("error", "warning", "info")

#: Layout names ``index_dataset`` can report.
LAYOUTS: tuple[str, ...] = (
    "flat",
    "class_folders",
    "split_folders",
    "split_class_folders",
    "manifest",
)
#: Where labels / splits came from.
SOURCES: tuple[str, ...] = ("folders", "manifest", "none")

#: Column order of ``to_records`` / ``to_csv``.
RECORD_FIELDS: tuple[str, ...] = (
    "image_id",
    "relpath",
    "label",
    "split",
    "group",
    "status",
    "format",
    "extension",
    "bytes",
    "width",
    "height",
    "mode",
    "channels",
)

#: A label with fewer usable images than this is named in the caveats.
FEW_IMAGES_PER_LABEL = 10
#: Largest / smallest label count at or above this is named in the caveats.
IMBALANCE_RATIO = 10.0


@dataclass(frozen=True)
class ImageRecord:
    """One image file. ``image_id`` is the SHA-256 (hex) of the file bytes, ``None`` when the
    file was not hashed (empty, unreadable, over ``LoadLimits.max_bytes``). ``width``/``height``
    are as stored in the header, before any EXIF orientation."""

    relpath: str
    status: str
    image_id: str | None = None
    bytes: int | None = None
    format: str | None = None
    extension: str = ""
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    channels: int | None = None
    label: str | None = None
    split: str | None = None
    group: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in RECORD_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImageRecord:
        def text(name: str) -> str | None:
            value = data.get(name)
            return None if value is None else str(value)

        def number(name: str) -> int | None:
            value = data.get(name)
            return None if value is None else int(value)

        return cls(
            relpath=str(data["relpath"]),
            status=str(data["status"]),
            image_id=text("image_id"),
            bytes=number("bytes"),
            format=text("format"),
            extension=str(data.get("extension") or ""),
            width=number("width"),
            height=number("height"),
            mode=text("mode"),
            channels=number("channels"),
            label=text("label"),
            split=text("split"),
            group=text("group"),
        )


@dataclass(frozen=True)
class IndexProblem:
    """Something the walk could not use or wants you to know. ``relpath`` is the path
    relative to the root (forward slashes), or the raw manifest value for manifest rows."""

    code: str
    relpath: str = ""
    detail: str = ""

    @property
    def severity(self) -> str:
        return PROBLEM_CODES[self.code][0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "relpath": self.relpath,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexProblem:
        return cls(
            code=str(data["code"]),
            relpath=str(data.get("relpath", "")),
            detail=str(data.get("detail", "")),
        )


@dataclass(frozen=True)
class Caveat:
    """A plain-language remark about the dataset as a whole, with a stable code."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class WalkStats:
    """What the walk saw besides the indexed images."""

    dirs: int = 0
    hidden_skipped: int = 0
    other_files: int = 0
    symlinks_skipped: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "dirs": self.dirs,
            "hidden_skipped": self.hidden_skipped,
            "other_files": self.other_files,
            "symlinks_skipped": self.symlinks_skipped,
        }


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return {k: counter[k] for k in sorted(counter)}


@dataclass(frozen=True)
class DatasetIndex:
    """The result of ``index_dataset``: one record per image file plus how it was read.

    ``layout`` is one of ``LAYOUTS``; ``layout_reasons`` says in words why it was chosen.
    ``settings`` records the arguments and limits used (no absolute paths).
    """

    records: tuple[ImageRecord, ...]
    layout: str
    layout_reasons: tuple[str, ...] = ()
    label_source: str = "none"
    split_source: str = "none"
    problems: tuple[IndexProblem, ...] = ()
    truncated: bool = False
    walk: WalkStats = field(default_factory=WalkStats)
    settings: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    schema_version: str = SCHEMA_VERSION

    # ---- views ---------------------------------------------------------------------------

    @property
    def ok_records(self) -> tuple[ImageRecord, ...]:
        """Records with status ``ok`` (usable images)."""
        return tuple(r for r in self.records if r.ok)

    def counts_by_status(self) -> dict[str, int]:
        return _sorted_counts(Counter(r.status for r in self.records))

    def counts_by_label(self) -> dict[str, int]:
        """Usable images per label (records without a label are not counted)."""
        return _sorted_counts(Counter(r.label for r in self.ok_records if r.label is not None))

    def counts_by_split(self) -> dict[str, int]:
        """Usable images per split (records without a split are not counted)."""
        return _sorted_counts(Counter(r.split for r in self.ok_records if r.split is not None))

    def counts_by_format(self) -> dict[str, int]:
        return _sorted_counts(Counter(r.format for r in self.ok_records if r.format))

    def counts_by_mode(self) -> dict[str, int]:
        return _sorted_counts(Counter(r.mode for r in self.ok_records if r.mode))

    def counts_by_problem(self) -> dict[str, int]:
        return _sorted_counts(Counter(p.code for p in self.problems))

    def duplicates(self) -> dict[str, tuple[str, ...]]:
        """image_id -> relpaths, for every image_id carried by more than one file."""
        groups: dict[str, list[str]] = defaultdict(list)
        for r in self.records:
            if r.image_id is not None:
                groups[r.image_id].append(r.relpath)
        return {k: tuple(sorted(v)) for k, v in sorted(groups.items()) if len(v) > 1}

    # ---- plain language ------------------------------------------------------------------

    def caveats(self) -> tuple[Caveat, ...]:
        """Remarks about the dataset as a whole, most important first."""
        out: list[Caveat] = []
        ok = self.ok_records
        if not self.records:
            out.append(Caveat("dataset.empty", "No image files were found under the root."))
        if self.truncated:
            out.append(
                Caveat(
                    "dataset.truncated",
                    "A limit stopped the walk: the index is INCOMPLETE "
                    "(see the walk.max_* / manifest.max_rows problems).",
                )
            )
        bad = len(self.records) - len(ok)
        if bad:
            statuses = {k: v for k, v in self.counts_by_status().items() if k != "ok"}
            listed = ", ".join(f"{k} {v}" for k, v in statuses.items())
            out.append(Caveat("dataset.problem_files", f"{bad} file(s) cannot be used ({listed})."))
        dups = self.duplicates()
        if dups:
            n_files = sum(len(v) for v in dups.values())
            out.append(
                Caveat(
                    "dataset.duplicate_files",
                    f"{len(dups)} image_id(s) appear more than once ({n_files} files with "
                    "identical bytes).",
                )
            )
            by_id: dict[str, list[ImageRecord]] = defaultdict(list)
            for r in self.records:
                if r.image_id in dups:
                    by_id[r.image_id].append(r)
            cross_split = sum(
                1 for rs in by_id.values() if len({r.split for r in rs if r.split}) > 1
            )
            if cross_split:
                out.append(
                    Caveat(
                        "dataset.duplicates_across_splits",
                        f"{cross_split} of them sit in more than one split: identical images "
                        "in training and evaluation make scores look better than they are.",
                    )
                )
            cross_label = sum(
                1 for rs in by_id.values() if len({r.label for r in rs if r.label}) > 1
            )
            if cross_label:
                out.append(
                    Caveat(
                        "dataset.duplicates_across_labels",
                        f"{cross_label} of them carry different labels: at least one label "
                        "is wrong.",
                    )
                )
        labels = self.counts_by_label()
        if self.label_source != "none":
            unlabelled = sum(1 for r in ok if r.label is None)
            if unlabelled:
                out.append(
                    Caveat(
                        "dataset.unlabelled",
                        f"{unlabelled} usable image(s) have no label.",
                    )
                )
            if len(labels) == 1:
                (only,) = labels
                out.append(
                    Caveat(
                        "dataset.single_label",
                        f"Only one label was found ({only!r}). If that folder only holds the "
                        "images, index with labels='none'.",
                    )
                )
            few = [f"{k} ({v})" for k, v in labels.items() if v < FEW_IMAGES_PER_LABEL]
            if few:
                out.append(
                    Caveat(
                        "dataset.few_images_per_label",
                        f"Labels with fewer than {FEW_IMAGES_PER_LABEL} usable images: "
                        + ", ".join(few)
                        + ".",
                    )
                )
            if len(labels) > 1:
                hi, lo = max(labels.values()), min(labels.values())
                if hi / lo >= IMBALANCE_RATIO:
                    out.append(
                        Caveat(
                            "dataset.label_imbalance",
                            f"The largest label has {hi / lo:.0f}x as many images as the "
                            f"smallest ({hi} vs {lo}).",
                        )
                    )
            folded: dict[str, list[str]] = defaultdict(list)
            for k in labels:
                folded[" ".join(k.casefold().split())].append(k)
            similar = [v for v in folded.values() if len(v) > 1]
            if similar:
                pairs = "; ".join(" / ".join(repr(x) for x in v) for v in similar)
                out.append(
                    Caveat(
                        "dataset.similar_labels",
                        f"Labels that differ only in case or spaces: {pairs}.",
                    )
                )
        formats = self.counts_by_format()
        if len(formats) > 1:
            out.append(
                Caveat(
                    "dataset.mixed_formats",
                    "Mixed file formats ("
                    + ", ".join(f"{k} {v}" for k, v in formats.items())
                    + "): lossy JPEG next to lossless files can become a shortcut a model "
                    "learns instead of the content.",
                )
            )
        modes = self.counts_by_mode()
        if len(modes) > 1:
            out.append(
                Caveat(
                    "dataset.mixed_modes",
                    "Mixed pixel modes ("
                    + ", ".join(f"{k} {v}" for k, v in modes.items())
                    + "): convert to one mode (for example RGB) before training.",
                )
            )
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        """Suggested actions (plain language, derived from the caveats)."""
        codes = {c.code for c in self.caveats()}
        steps: list[str] = []
        if "dataset.truncated" in codes:
            steps.append("Raise the limit in IndexLimits or index a smaller folder.")
        if "dataset.problem_files" in codes:
            steps.append("Fix or remove the files listed under problems with status not 'ok'.")
        if "dataset.duplicate_files" in codes:
            steps.append(
                "Review index.duplicates(): keep one copy, or keep copies in the same split."
            )
        if self.records and self.split_source == "none":
            steps.append(
                "No split was given: when you make one, keep identical images (same "
                "image_id) in the same split."
            )
        if self.records:
            steps.append(
                "Exact duplicates are found here; to decode every image and find "
                "near-duplicates, leakage between splits and class balance, run "
                "check_dataset(index, root)."
            )
        return tuple(steps)

    def summary(self) -> str:
        """A few plain-language lines: what was found, caveats, next steps."""
        ok = self.ok_records
        lines = [f"Dataset index ({SCHEMA_ID} {self.schema_version})", f"Layout: {self.layout}"]
        lines += [f"  why: {r}" for r in self.layout_reasons]
        lines.append(
            f"Files: {len(self.records)} image file(s) indexed, {len(ok)} usable, "
            f"{len(self.records) - len(ok)} not usable."
        )
        labels = self.counts_by_label()
        if labels:
            shown = ", ".join(f"{k} {v}" for k, v in labels.items())
            lines.append(f"Labels ({len(labels)}): {shown}")
        else:
            lines.append(f"Labels: none (source: {self.label_source})")
        splits = self.counts_by_split()
        lines.append(
            "Splits: " + (", ".join(f"{k} {v}" for k, v in splits.items()) if splits else "none")
        )
        formats = self.counts_by_format()
        if formats:
            lines.append("Formats: " + ", ".join(f"{k} {v}" for k, v in formats.items()))
        sized = [r for r in ok if r.width is not None and r.height is not None]
        if sized:
            smallest = min(sized, key=lambda r: ((r.width or 0) * (r.height or 0), r.relpath))
            largest = max(sized, key=lambda r: ((r.width or 0) * (r.height or 0), r.relpath))
            lines.append(
                f"Sizes: {smallest.width}x{smallest.height} to {largest.width}x{largest.height} px"
            )
        w = self.walk
        lines.append(
            f"Skipped: {w.hidden_skipped} hidden, {w.other_files} other file(s), "
            f"{w.symlinks_skipped} symbolic link(s)"
        )
        if self.problems:
            sev = Counter(p.severity for p in self.problems)
            by_code = ", ".join(f"{k} {v}" for k, v in self.counts_by_problem().items())
            lines.append(
                f"Problems: {len(self.problems)} "
                f"({sev['error']} error, {sev['warning']} warning, {sev['info']} info): {by_code}"
            )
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
            "schema": SCHEMA_ID,
            "schema_version": self.schema_version,
            "library_version": __version__,
            "layout": self.layout,
            "layout_reasons": list(self.layout_reasons),
            "label_source": self.label_source,
            "split_source": self.split_source,
            "truncated": self.truncated,
            "walk": self.walk.to_dict(),
            "settings": self.settings,
            "counts": {
                "records": len(self.records),
                "ok": len(self.ok_records),
                "by_status": self.counts_by_status(),
                "by_label": self.counts_by_label(),
                "by_split": self.counts_by_split(),
                "by_format": self.counts_by_format(),
                "by_problem": self.counts_by_problem(),
            },
            "caveats": [c.to_dict() for c in self.caveats()],
        }

    def to_dict(self) -> dict[str, Any]:
        """The whole index as one JSON-serialisable dict (schema ``aiimagekit.dataset_index``)."""
        out = self._header()
        out["records"] = self.to_records()
        out["problems"] = [p.to_dict() for p in self.problems]
        return out

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False
        )

    def to_records(self) -> list[dict[str, Any]]:
        """One dict per record, keys in ``RECORD_FIELDS`` order."""
        return [r.to_dict() for r in self.records]

    def to_jsonl(self, path: str | os.PathLike[str]) -> None:
        """Write a header line (``"type": "header"``), one line per record (``"type":
        "record"``) and one per problem (``"type": "problem"``). UTF-8, ``\\n`` line ends."""
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_line({"type": "header", **self._header()}))
            for r in self.records:
                fh.write(_line({"type": "record", **r.to_dict()}))
            for p in self.problems:
                fh.write(_line({"type": "problem", **p.to_dict()}))

    def to_csv(self, path: str | os.PathLike[str]) -> None:
        """Records only, one row each, columns ``RECORD_FIELDS`` (``None`` -> empty cell).

        A flat export for spreadsheets and data-frame tools; layout, settings and problems
        are not in it (use ``to_jsonl`` for a lossless file). Text cells that start like a
        spreadsheet formula (``=``, ``+``, ``-``, ``@``, tab, carriage return) or with an
        apostrophe get a leading apostrophe (D-063); numbers are written as they are."""
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(RECORD_FIELDS)
            for r in self.records:
                writer.writerow(
                    [
                        "" if v is None else escape_text(v) if isinstance(v, str) else v
                        for v in r.to_dict().values()
                    ]
                )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetIndex:
        """Rebuild from ``to_dict()`` output. Raises ``InvalidParameterError`` when the dict
        is not a valid index (see ``validate_index``); derived parts (counts, caveats) are
        recomputed, not read."""
        from .schema import validate_index

        errors = validate_index(data)
        if errors:
            raise InvalidParameterError("not a valid dataset index: " + "; ".join(errors[:5]))
        walk = data.get("walk") or {}
        return cls(
            records=tuple(ImageRecord.from_dict(r) for r in data["records"]),
            layout=data["layout"],
            layout_reasons=tuple(data.get("layout_reasons", ())),
            label_source=data["label_source"],
            split_source=data["split_source"],
            problems=tuple(IndexProblem.from_dict(p) for p in data["problems"]),
            truncated=bool(data["truncated"]),
            walk=WalkStats(**{k: int(walk.get(k, 0)) for k in WalkStats().to_dict()}),
            settings=dict(data.get("settings") or {}),
            schema_version=data["schema_version"],
        )

    @classmethod
    def from_jsonl(cls, path: str | os.PathLike[str]) -> DatasetIndex:
        """Read a file written by ``to_jsonl``."""
        header: dict[str, Any] | None = None
        records: list[dict[str, Any]] = []
        problems: list[dict[str, Any]] = []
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
                elif kind == "record":
                    records.append(obj)
                elif kind == "problem":
                    problems.append(obj)
                else:
                    raise InvalidParameterError(f"line {no}: unexpected line type {kind!r}")
        if header is None:
            raise InvalidParameterError("empty file: no header line")
        return cls.from_dict({**header, "records": records, "problems": problems})


def _line(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
