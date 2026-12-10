"""``index_dataset``: walk a folder of images (or read a manifest) into a ``DatasetIndex``.

Safety rules, in order of the walk:

- the root is resolved once; nothing outside it is opened. Symbolic links are skipped by
  default (``follow_symlinks=False``); when followed, a link whose target leaves the root is
  refused and a folder reached twice is not entered again;
- hidden entries (name starting with ``.``) and ``__MACOSX`` folders are skipped;
- counts are capped by ``IndexLimits``; a cap stops the walk and marks the index truncated;
- each file is hashed by streaming (never more than ``LoadLimits.max_bytes``), its format
  sniffed from magic bytes and checked against the allow-list, then its header read by
  Pillow with only that format's plugin, under the same dimension and pixel limits as
  ``load_image`` (decompression-bomb guard). Pixel data is not decoded.

No problem with one file stops the walk: it becomes a record status and an ``IndexProblem``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import struct
import unicodedata
import warnings
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

from .._version import __version__
from ..core.exceptions import InvalidParameterError
from ..core.limits import UNSUPPORTED_FORMATS, LoadLimits
from ..io.loader import SNIFF_BYTES, sniff_format
from .model import DatasetIndex, ImageRecord, IndexProblem, WalkStats

LabelMode = Literal["auto", "folders", "manifest", "none"]
SplitMode = Literal["auto", "folders", "none"]

#: Extensions indexed by default. GIF, HEIF and AVIF are included so they are *reported*
#: (status ``unsupported_format``) rather than silently ignored.
DEFAULT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".jpe",
        ".png",
        ".webp",
        ".tif",
        ".tiff",
        ".bmp",
        ".gif",
        ".heic",
        ".heif",
        ".avif",
    }
)
#: Extension -> the format its content should have (for ``file.extension_mismatch``).
EXTENSION_FORMATS: dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jpe": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".bmp": "BMP",
    ".gif": "GIF",
    ".heic": "HEIF",
    ".heif": "HEIF",
    ".avif": "AVIF",
}
#: Folder or manifest split name (lower-cased) -> canonical split.
SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}
_SKIPPED_DIRS = frozenset({"__MACOSX"})
_MANIFEST_HINTS = (".csv", ".jsonl", ".ndjson")
_CHUNK = 1 << 20
_MAX_DETAIL = 300


@dataclass(frozen=True)
class IndexLimits:
    """Caps on the walk. Reaching ``max_files``, ``max_entries`` or ``max_manifest_rows``
    stops reading and marks the index ``truncated`` (never a silent partial result)."""

    #: Image files indexed (by extension), at most.
    max_files: int = 200_000
    #: Directory entries looked at (any kind, hidden ones included), at most.
    max_entries: int = 1_000_000
    #: Folder depth below the root, at most.
    max_depth: int = 32
    #: Manifest file size, at most.
    max_manifest_bytes: int = 256 * 1024 * 1024
    #: Manifest data rows, at most.
    max_manifest_rows: int = 200_000

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise InvalidParameterError(f"IndexLimits.{name} must be a positive integer")


# ---- path helpers ------------------------------------------------------------------------


def _inside(path: str, root: str) -> bool:
    """``path`` equals ``root`` or lies below it (both absolute, normalised)."""
    a, b = os.path.normcase(path), os.path.normcase(root)
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:  # different drives on Windows
        return False


def _relpath(path: str, root: str) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def _clip(text: str) -> str:
    return text if len(text) <= _MAX_DETAIL else text[: _MAX_DETAIL - 3] + "..."


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# ---- the walk ----------------------------------------------------------------------------


@dataclass
class _Walk:
    files: list[tuple[tuple[str, ...], str]] = field(default_factory=list)
    problems: list[IndexProblem] = field(default_factory=list)
    dirs: int = 0
    hidden: int = 0
    other: int = 0
    links: int = 0
    entries: int = 0
    truncated: bool = False


def _walk(root: str, extensions: frozenset[str], follow: bool, lim: IndexLimits) -> _Walk:
    """Image files under ``root`` as (relative parts, absolute path), sorted by name."""
    w = _Walk()
    visited = {os.path.normcase(root)}

    def visit(directory: str, parts: tuple[str, ...]) -> bool:
        if w.truncated:
            return False
        w.dirs += 1
        try:
            with os.scandir(directory) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            rel = "/".join(parts) or "."
            w.problems.append(IndexProblem("walk.unreadable_dir", rel, _clip(str(exc.strerror))))
            return True
        for entry in entries:
            w.entries += 1
            if w.entries > lim.max_entries:
                w.problems.append(
                    IndexProblem(
                        "walk.max_entries", "/".join(parts), f"max_entries={lim.max_entries}"
                    )
                )
                w.truncated = True
                return False
            name = entry.name
            rel_parts = (*parts, name)
            rel = "/".join(rel_parts)
            if name.startswith(".") or name in _SKIPPED_DIRS:
                w.hidden += 1
                continue
            try:
                is_link = entry.is_symlink()
                if is_link:
                    if not follow:
                        w.links += 1
                        w.problems.append(IndexProblem("walk.symlink_skipped", rel))
                        continue
                    target = os.path.realpath(entry.path)
                    if not _inside(target, root):
                        w.links += 1
                        w.problems.append(IndexProblem("walk.symlink_outside_root", rel))
                        continue
                is_dir = entry.is_dir(follow_symlinks=follow)
                is_file = not is_dir and entry.is_file(follow_symlinks=follow)
            except OSError as exc:
                w.problems.append(IndexProblem("walk.unreadable_dir", rel, _clip(str(exc))))
                continue
            if is_dir:
                if len(rel_parts) > lim.max_depth:
                    w.problems.append(
                        IndexProblem("walk.too_deep", rel, f"max_depth={lim.max_depth}")
                    )
                    continue
                key = os.path.normcase(os.path.realpath(entry.path))
                if key in visited:
                    w.problems.append(IndexProblem("walk.symlink_loop", rel))
                    continue
                visited.add(key)
                if not visit(entry.path, rel_parts):
                    return False
            elif is_file and os.path.splitext(name)[1].lower() in extensions:
                if len(w.files) >= lim.max_files:
                    w.problems.append(
                        IndexProblem("walk.max_files", rel, f"max_files={lim.max_files}")
                    )
                    w.truncated = True
                    return False
                w.files.append((rel_parts, entry.path))
            else:
                w.other += 1
        return True

    visit(root, ())
    return w


# ---- one file ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Probe:
    status: str
    image_id: str | None = None
    size: int | None = None
    fmt: str | None = None
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    channels: int | None = None
    problems: tuple[tuple[str, str], ...] = ()


_Dims = tuple[int | None, int | None, str | None, int | None]


def _stored_size(img: Image.Image) -> tuple[int, int]:
    """(width, height) as stored. Pillow's TIFF plugin reports the size after orientation."""
    tags = getattr(img, "tag_v2", None)
    if tags is not None and 256 in tags and 257 in tags:
        return int(tags[256]), int(tags[257])
    return img.width, img.height


def _limit_breach(width: int, height: int, lim: LoadLimits) -> str | None:
    if width > lim.max_width:
        return f"width {width} > max_width={lim.max_width}"
    if height > lim.max_height:
        return f"height {height} > max_height={lim.max_height}"
    if width * height > lim.max_pixels:
        return f"{width * height} pixels > max_pixels={lim.max_pixels}"
    return None


def _probe(path: str, ext: str, lim: LoadLimits, read_headers: bool) -> _Probe:
    try:
        size = os.stat(path).st_size
        if size == 0:
            return _Probe("empty", size=0, problems=(("file.empty", ""),))
        if size > lim.max_bytes:
            detail = f"{size} bytes > max_bytes={lim.max_bytes}"
            return _Probe("too_large", size=size, problems=(("file.too_large", detail),))
        digest = hashlib.sha256()
        read = 0
        with open(path, "rb") as fh:
            head = fh.read(SNIFF_BYTES)
            digest.update(head)
            read = len(head)
            while chunk := fh.read(_CHUNK):
                read += len(chunk)
                if read > lim.max_bytes:  # grew since stat
                    detail = f"more than max_bytes={lim.max_bytes}"
                    return _Probe("too_large", problems=(("file.too_large", detail),))
                digest.update(chunk)
    except OSError as exc:
        return _Probe("unreadable", problems=(("file.unreadable", _clip(str(exc.strerror))),))
    notes: list[tuple[str, str]] = []
    fmt = sniff_format(head)
    expected = EXTENSION_FORMATS.get(ext)
    if fmt is not None and expected is not None and fmt != expected:
        notes.append(("file.extension_mismatch", f"extension {ext} but content is {fmt}"))
    base = _Probe("ok", image_id=digest.hexdigest(), size=read, fmt=fmt)

    def done(
        status: str, code: str = "", detail: str = "", dims: _Dims = (None, None, None, None)
    ) -> _Probe:
        if code:
            notes.append((code, detail))
        width, height, mode, channels = dims
        return replace(
            base,
            status=status,
            problems=tuple(notes),
            width=width,
            height=height,
            mode=mode,
            channels=channels,
        )

    if fmt is None:
        return done("unrecognised", "file.unrecognised", "magic bytes match no known format")
    if fmt in UNSUPPORTED_FORMATS or fmt not in lim.allowed_formats:
        return done("unsupported_format", "file.unsupported_format", f"format {fmt} not allowed")
    if not read_headers:
        return done("ok")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(path, formats=[fmt]) as img:
                width, height = _stored_size(img)
                mode = img.mode
                channels = len(img.getbands())
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            return done("too_large", "file.too_large", _clip(f"decoder guard: {exc}"))
        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError,
            EOFError,
            struct.error,
        ) as exc:
            return done("bad_header", "file.bad_header", _clip(f"{type(exc).__name__}: {exc}"))
    if width <= 0 or height <= 0:
        return done("bad_header", "file.bad_header", f"invalid dimensions {width}x{height}")
    dims: _Dims = (width, height, mode, channels)
    breach = _limit_breach(width, height, lim)
    if breach:
        return done("too_large", "file.too_large", breach, dims)
    return done("ok", dims=dims)


# ---- manifest ----------------------------------------------------------------------------


@dataclass
class _Manifest:
    rows: list[tuple[int, dict[str, str | None]]] = field(default_factory=list)
    columns: tuple[str, ...] = ()
    problems: list[IndexProblem] = field(default_factory=list)
    truncated: bool = False


def _cell(value: Any) -> str | None:
    """A manifest value as text: strings stripped (empty -> None), numbers as text."""
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float | str):
        text = str(value).strip()
        return text or None
    raise ValueError(f"unsupported value type {type(value).__name__}")


def _manifest_rows(path: Path) -> Iterator[tuple[int, Any]]:
    """(line number, raw row) pairs; a raw row is a dict, or an error string."""
    suffix = path.suffix.lower()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        if suffix == ".csv":
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise InvalidParameterError(f"manifest {path.name}: no header row")
            try:
                for row in reader:
                    yield reader.line_num, row
            except csv.Error as exc:
                yield reader.line_num, f"CSV error: {exc}"
        else:
            for no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    yield no, f"not JSON: {exc.msg}"
                    continue
                yield no, obj if isinstance(obj, dict) else "line is not a JSON object"


def _read_manifest(path: Path, lim: IndexLimits) -> _Manifest:
    suffix = path.suffix.lower()
    if suffix not in _MANIFEST_HINTS:
        raise InvalidParameterError(f"manifest {path.name}: use a .csv, .jsonl or .ndjson file")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise InvalidParameterError(f"manifest {path.name}: {exc.strerror}") from exc
    if size > lim.max_manifest_bytes:
        raise InvalidParameterError(
            f"manifest {path.name} is {size} bytes > max_manifest_bytes={lim.max_manifest_bytes}"
        )
    m = _Manifest()
    columns: set[str] = set()
    try:
        for no, raw in _manifest_rows(path):
            if len(m.rows) >= lim.max_manifest_rows:
                m.problems.append(
                    IndexProblem("manifest.max_rows", "", f"line {no}: max_manifest_rows reached")
                )
                m.truncated = True
                break
            if isinstance(raw, str):
                m.problems.append(IndexProblem("manifest.bad_row", "", f"line {no}: {raw}"))
                continue
            try:
                row = {str(k).strip().lower(): _cell(v) for k, v in raw.items() if k is not None}
            except ValueError as exc:
                m.problems.append(IndexProblem("manifest.bad_row", "", f"line {no}: {exc}"))
                continue
            columns |= set(row)
            m.rows.append((no, row))
    except UnicodeDecodeError as exc:
        raise InvalidParameterError(f"manifest {path.name} is not UTF-8 text") from exc
    except OSError as exc:
        raise InvalidParameterError(f"manifest {path.name}: {exc.strerror}") from exc
    if m.rows and "path" not in columns:
        raise InvalidParameterError(f"manifest {path.name} has no 'path' column")
    m.columns = tuple(sorted(columns))
    return m


def _resolve_manifest_path(raw: str, root: str, follow: bool) -> tuple[str | None, str | None, str]:
    """(relpath, absolute path) of a manifest entry, or (None, None, problem code)."""
    text = raw.replace("\\", "/")
    lexical = os.path.normpath(text if os.path.isabs(text) else os.path.join(root, text))
    if not _inside(lexical, root) or lexical == root:
        return None, None, "manifest.outside_root"
    real = os.path.realpath(lexical)
    if not _inside(real, root):
        return None, None, "manifest.outside_root"
    if os.path.normcase(real) != os.path.normcase(lexical) and not follow:
        return None, None, "manifest.symlink_skipped"
    if not os.path.isfile(real):
        return None, None, "manifest.missing_file"
    return _relpath(lexical, root), real, ""


# ---- layout ------------------------------------------------------------------------------


@dataclass
class _Plan:
    layout: str
    label_source: str
    split_source: str
    reasons: list[str]
    split_depth: bool  # first folder is the split
    label_depth: int | None  # index of the label folder in the relative parts


def _names(items: Iterable[str]) -> str:
    return ", ".join(repr(x) for x in sorted(items))


def _plan_folders(files: list[tuple[tuple[str, ...], str]], labels: str, splits: str) -> _Plan:
    reasons: list[str] = []
    top_dirs = {parts[0] for parts, _ in files if len(parts) > 1}
    split_dirs = {d for d in top_dirs if d.lower() in SPLIT_ALIASES}
    use_splits = False
    if splits == "folders":
        if not split_dirs:
            raise InvalidParameterError(
                "splits='folders' but no top-level folder is named train, val or test "
                f"(or an alias: {', '.join(sorted(SPLIT_ALIASES))})"
            )
        use_splits = True
        reasons.append(f"splits='folders': split folders {_names(split_dirs)}")
        others = top_dirs - split_dirs
        if others:
            reasons.append(
                f"top-level folders that are not split names have no split: {_names(others)}"
            )
    elif splits == "auto" and split_dirs:
        if split_dirs == top_dirs:
            use_splits = True
            reasons.append(
                f"every top-level folder holding images is a split name ({_names(split_dirs)}): "
                "splits from folders"
            )
        else:
            reasons.append(
                f"top-level folders mix split names ({_names(split_dirs)}) and other names "
                f"({_names(top_dirs - split_dirs)}): split folders not used"
            )
    elif splits == "none":
        reasons.append("splits='none': split folders not read")
    canon = Counter(SPLIT_ALIASES[d.lower()] for d in split_dirs) if use_splits else Counter()
    merged = [k for k, v in canon.items() if v > 1]
    if merged:
        reasons.append(f"several folders map to the same split: {_names(merged)}")
    depth = 1 if use_splits else 0
    if labels == "none":
        reasons.append("labels='none': labels not read")
        label_depth: int | None = None
    else:
        sub = {
            parts[depth]
            for parts, _ in files
            if len(parts) > depth + 1 and (not use_splits or parts[0] in split_dirs)
        }
        if sub or labels == "folders":
            label_depth = depth
            where = "below the split folders" if use_splits else "at the top level"
            reasons.append(
                f"{len(sub)} folder name(s) {where} hold images: labels from folder names"
                if labels == "auto"
                else f"labels='folders': labels from the folder names {where}"
            )
        else:
            label_depth = None
            reasons.append(
                "no folder below "
                + ("the split folders" if use_splits else "the root")
                + " holds images: no labels"
            )
    if use_splits:
        layout = "split_class_folders" if label_depth is not None else "split_folders"
    else:
        layout = "class_folders" if label_depth is not None else "flat"
    return _Plan(
        layout=layout,
        label_source="folders" if label_depth is not None else "none",
        split_source="folders" if use_splits else "none",
        reasons=reasons,
        split_depth=use_splits,
        label_depth=label_depth,
    )


# ---- entry point -------------------------------------------------------------------------


def index_dataset(
    root: str | os.PathLike[str],
    *,
    labels: LabelMode = "auto",
    manifest: str | os.PathLike[str] | None = None,
    splits: SplitMode = "auto",
    follow_symlinks: bool = False,
    extensions: Iterable[str] | None = None,
    read_headers: bool = True,
    limits: IndexLimits | None = None,
    load_limits: LoadLimits | None = None,
) -> DatasetIndex:
    """Index every image file under ``root`` into a ``DatasetIndex``.

    ``labels``: ``"auto"`` (manifest if given, else class folders when sub-folders hold
    images, else none), ``"folders"``, ``"manifest"`` (needs ``manifest``) or ``"none"``.
    ``manifest``: a ``.csv`` (header row) or ``.jsonl`` file with a ``path`` column relative
    to ``root`` and optional ``label``, ``split`` and ``group`` columns.
    ``splits``: ``"auto"`` (split folders train/val/test and aliases when every top-level
    folder is one; the manifest ``split`` column), ``"folders"`` or ``"none"``.

    The layout chosen and why are in ``DatasetIndex.layout`` / ``.layout_reasons``. Bad
    arguments, a missing root and an unusable manifest raise ``InvalidParameterError``;
    everything wrong with individual files or rows is reported, never raised.
    """
    if labels not in ("auto", "folders", "manifest", "none"):
        raise InvalidParameterError(f"labels must be auto, folders, manifest or none: {labels!r}")
    if splits not in ("auto", "folders", "none"):
        raise InvalidParameterError(f"splits must be auto, folders or none: {splits!r}")
    if labels == "manifest" and manifest is None:
        raise InvalidParameterError("labels='manifest' needs manifest=<path to .csv/.jsonl>")
    if manifest is not None and labels not in ("auto", "manifest"):
        raise InvalidParameterError(
            f"a manifest was given, so labels must be auto or manifest, not {labels!r}"
        )
    if manifest is not None and splits == "folders":
        raise InvalidParameterError("with a manifest, splits come from its 'split' column")
    ilim = limits or IndexLimits()
    llim = load_limits or LoadLimits()
    exts = frozenset(
        e.lower() if e.startswith(".") else "." + e.lower()
        for e in (DEFAULT_EXTENSIONS if extensions is None else extensions)
    )
    if not exts:
        raise InvalidParameterError("extensions must not be empty")
    root_real = os.path.realpath(os.fspath(root))
    if not os.path.isdir(root_real):
        raise InvalidParameterError(f"root is not a folder: {Path(root).name!r}")

    walk = _walk(root_real, exts, follow_symlinks, ilim)
    problems: list[IndexProblem] = list(walk.problems)
    truncated = walk.truncated
    # (relpath, absolute path, label, split, group)
    entries: list[tuple[str, str, str | None, str | None, str | None]] = []

    if manifest is not None:
        mpath = Path(manifest)
        m = _read_manifest(mpath, ilim)
        problems += m.problems
        truncated = truncated or m.truncated
        has_label = "label" in m.columns
        use_split = "split" in m.columns and splits != "none"
        reasons = [f"manifest {mpath.name!r} given: {len(m.rows)} row(s)"]
        reasons.append(
            "labels from its 'label' column" if has_label else "it has no 'label' column: no labels"
        )
        if "split" in m.columns:
            reasons.append(
                "splits from its 'split' column"
                if use_split
                else "splits='none': 'split' column not read"
            )
        if "group" in m.columns:
            reasons.append("groups from its 'group' column")
        plan_layout, label_source = "manifest", ("manifest" if has_label else "none")
        split_source = "manifest" if use_split else "none"
        seen: set[str] = set()
        unknown_splits: Counter[str] = Counter()
        for no, row in m.rows:
            raw = row.get("path")
            if not raw:
                problems.append(IndexProblem("manifest.bad_row", "", f"line {no}: empty path"))
                continue
            rel, abs_path, code = _resolve_manifest_path(raw, root_real, follow_symlinks)
            if rel is None or abs_path is None:
                problems.append(IndexProblem(code, _clip(raw), f"line {no}"))
                continue
            if rel in seen:
                problems.append(IndexProblem("manifest.duplicate_path", rel, f"line {no}"))
                continue
            seen.add(rel)
            label = row.get("label")
            split = row.get("split") if use_split else None
            if split is not None:
                canon = SPLIT_ALIASES.get(split.lower())
                if canon is None:
                    unknown_splits[split] += 1
                else:
                    split = canon
            group = row.get("group")
            entries.append(
                (
                    rel,
                    abs_path,
                    _nfc(label) if label else None,
                    split,
                    _nfc(group) if group else None,
                )
            )
        for value, n in sorted(unknown_splits.items()):
            problems.append(
                IndexProblem(
                    "manifest.unknown_split", "", f"split {value!r} on {n} row(s), kept as is"
                )
            )
        for parts, _abs in walk.files:
            rel = "/".join(parts)
            if rel not in seen:
                problems.append(IndexProblem("manifest.unlisted_file", rel))
    else:
        plan = _plan_folders(walk.files, labels, splits)
        reasons = plan.reasons
        plan_layout, label_source, split_source = plan.layout, plan.label_source, plan.split_source
        split_names = {
            p[0]
            for p, _ in walk.files
            if plan.split_depth and len(p) > 1 and p[0].lower() in SPLIT_ALIASES
        }
        for parts, abs_path in walk.files:
            split = None
            if plan.split_depth and len(parts) > 1 and parts[0] in split_names:
                split = SPLIT_ALIASES[parts[0].lower()]
            label = None
            d = plan.label_depth
            if d is not None and len(parts) > d + 1 and (d == 0 or split is not None):
                label = _nfc(parts[d])
            entries.append(("/".join(parts), abs_path, label, split, None))
        loose = [e[0] for e in entries if plan.label_depth is not None and e[2] is None]
        if loose:
            reasons.append(f"{len(loose)} image(s) sit outside any label folder: no label")
    try:
        top = [] if manifest is not None else os.listdir(root_real)
    except OSError:
        top = []
    stray = sorted(n for n in top if n.lower().endswith(_MANIFEST_HINTS) and n[:1] != ".")
    if stray:
        reasons.append(f"{_names(stray)} sit(s) in the root: pass manifest=... to use it")

    records: list[ImageRecord] = []
    for rel, abs_path, label, split, group in entries:
        ext = os.path.splitext(rel)[1].lower()
        p = _probe(abs_path, ext, llim, read_headers)
        problems += [IndexProblem(code, rel, detail) for code, detail in p.problems]
        if label_source != "none" and label is None:
            problems.append(IndexProblem("file.unlabelled", rel))
        records.append(
            ImageRecord(
                relpath=rel,
                status=p.status,
                image_id=p.image_id,
                bytes=p.size,
                format=p.fmt,
                extension=ext,
                width=p.width,
                height=p.height,
                mode=p.mode,
                channels=p.channels,
                label=label,
                split=split,
                group=group,
            )
        )
    records.sort(key=lambda r: r.relpath)
    problems.sort(key=lambda q: (q.relpath, q.code, q.detail))
    settings: dict[str, Any] = {
        "labels": labels,
        "splits": splits,
        "manifest": Path(manifest).name if manifest is not None else None,
        "follow_symlinks": follow_symlinks,
        "read_headers": read_headers,
        "extensions": sorted(exts),
        "limits": asdict(ilim),
        "load_limits": {
            "max_bytes": llim.max_bytes,
            "max_width": llim.max_width,
            "max_height": llim.max_height,
            "max_pixels": llim.max_pixels,
            "allowed_formats": sorted(llim.allowed_formats),
        },
        "created_by": f"aiimagekit {__version__}",
    }
    return DatasetIndex(
        records=tuple(records),
        layout=plan_layout,
        layout_reasons=tuple(reasons),
        label_source=label_source,
        split_source=split_source,
        problems=tuple(problems),
        truncated=truncated,
        walk=WalkStats(
            dirs=walk.dirs,
            hidden_skipped=walk.hidden,
            other_files=walk.other,
            symlinks_skipped=walk.links,
        ),
        settings=settings,
    )
