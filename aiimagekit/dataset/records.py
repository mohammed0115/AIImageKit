"""``build_records``: one row per usable image, image features as columns (schema
``aiimagekit.records``).

The records join a ``DatasetIndex`` and its ``DatasetQA`` on ``image_id`` and add classical
features (``aiimagekit.features``). Every column has a *role* from a closed set, written to
a sidecar ``schema.json`` next to the CSV, so a downstream tabular library knows what it may
train on (``feature``), what to predict (``target``), how to group folds (``group``) and
what it must never use as an input (``id``, ``path``, ``qa``, ``meta``, ``split``).
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import io
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from .._version import __version__
from ..core.exceptions import InvalidParameterError
from ..core.limits import LoadLimits
from ..core.types import FloatArray
from ..features.classical import (
    DEFAULT_FAMILIES,
    FEATURE_FAMILIES,
    check_families,
    feature_names,
    feature_vector,
)
from ._csv import ESCAPE_MARK, FORMULA_PREFIXES, escape_text, unescape_text
from .model import Caveat, DatasetIndex, ImageRecord
from .qa import index_fingerprint, read_and_decode
from .qa_model import QUALITY_CHECKS, DatasetQA, QAImage

RECORDS_SCHEMA_ID = "aiimagekit.records"
RECORDS_SCHEMA_VERSION = "1.0.0"

#: Closed set of column roles. ``id``: the row key (``image_id``); ``path``: where the file
#: is; ``target``: what to predict (``label``); ``group``: rows that must stay in one fold
#: (``group_id``); ``split``: the dataset's own train/val/test assignment; ``feature``: model
#: input; ``qa``: checks for filtering rows; ``meta``: facts about the file. Only ``feature``
#: columns are model inputs.
ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split", "feature", "qa", "meta")
#: Column value types: text, 64-bit float, 64-bit integer, boolean.
DTYPES: tuple[str, ...] = ("string", "float64", "int64", "bool")
#: Roles that at most one column may carry (``id``: exactly one).
SINGLE_ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split")
#: Feature family of the quality numbers when ``include_quality_as_features=True``.
QUALITY_FAMILY = "quality"

CSV_NAME = "records.csv"
PARQUET_NAME = "records.parquet"
SIDECAR_NAME = "schema.json"
#: How the CSV is written (also in the sidecar, key ``csv``).
CSV_DIALECT: dict[str, Any] = {
    "encoding": "utf-8",
    "delimiter": ",",
    "quotechar": '"',
    "line_terminator": "\n",
    "header": True,
    "null": "",
    "true": "true",
    "false": "false",
    "text_escape": {
        "applies_to": "string columns",
        "prefixes": list(FORMULA_PREFIXES),
        "mark": ESCAPE_MARK,
        "rule": "a string cell starting with one of prefixes or with mark is written with "
        "mark in front; readers remove one leading mark",
    },
}
#: An image group count below this is named in the caveats (too few for 5 grouped folds).
MIN_GROUPS = 5

_QUALITY_NORMALISATION = {
    "blur_score": "variance of the Laplacian of the grey image (unbounded, higher = sharper)",
    "exposure_mean_luma": "mean grey level, 0-255",
    "glare_fraction": "share of glare pixels, 0-1",
    "noise_sigma": "estimated noise standard deviation in grey levels",
}


@dataclass(frozen=True)
class RecordColumn:
    """One column: name, role (``ROLES``), dtype (``DTYPES``), whether it can be empty, and
    for ``feature`` columns its family and normalisation."""

    name: str
    role: str
    dtype: str
    nullable: bool
    description: str
    family: str | None = None
    normalisation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "description": self.description,
            "family": self.family,
            "normalisation": self.normalisation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordColumn:
        return cls(
            name=str(data["name"]),
            role=str(data["role"]),
            dtype=str(data["dtype"]),
            nullable=bool(data["nullable"]),
            description=str(data["description"]),
            family=None if data.get("family") is None else str(data["family"]),
            normalisation=(
                None if data.get("normalisation") is None else str(data["normalisation"])
            ),
        )


def _c(name: str, role: str, dtype: str, nullable: bool, description: str) -> RecordColumn:
    return RecordColumn(name, role, dtype, nullable, description)


#: Columns before the features.
KEY_COLUMNS: tuple[RecordColumn, ...] = (
    _c("image_id", "id", "string", False, "SHA-256 of the file bytes (the index image_id)"),
    _c("relpath", "path", "string", False, "first file carrying the image, relative to root"),
    _c("label", "target", "string", True, "label of that file (empty: unlabelled)"),
    _c("split", "split", "string", True, "split of that file (train, val, test; empty: none)"),
    _c("group_id", "group", "string", False, "near-duplicate and declared group (check_dataset)"),
)
#: Columns after the features (the QA facts of the image).
QA_COLUMNS: tuple[RecordColumn, ...] = (
    _c("status", "qa", "string", False, "QA status (always ok: other images are excluded)"),
    _c("n_files", "meta", "int64", False, "index files with these bytes"),
    _c("format", "meta", "string", False, "decoded file format"),
    _c("mode", "meta", "string", False, "source pixel mode"),
    _c("width", "meta", "int64", False, "decoded (upright) width in pixels"),
    _c("height", "meta", "int64", False, "decoded (upright) height in pixels"),
    _c("phash", "meta", "string", False, "64-bit DCT perceptual hash (hex)"),
    _c("low_detail", "qa", "bool", False, "near-uniform image, not joined by the hash"),
    _c("cluster_id", "qa", "string", False, "identical or near-identical images"),
    _c("leak", "qa", "bool", False, "the group has files in more than one split"),
    _c("label_conflict", "qa", "bool", False, "the cluster has files with more than one label"),
    _c("blur_score", "qa", "float64", True, "blur check number (empty: not measured)"),
    _c("blur_verdict", "qa", "string", True, "pass, fail or not_measured"),
    _c("exposure_mean_luma", "qa", "float64", True, "mean grey level 0-255"),
    _c("exposure_status", "qa", "string", True, "exposure status"),
    _c("exposure_verdict", "qa", "string", True, "pass, fail or not_measured"),
    _c("glare_fraction", "qa", "float64", True, "share of glare pixels"),
    _c("glare_verdict", "qa", "string", True, "pass, fail or not_measured"),
    _c("noise_sigma", "qa", "float64", True, "estimated noise in grey levels"),
    _c("noise_verdict", "qa", "string", True, "pass, fail or not_measured"),
)


def feature_columns(
    families: Iterable[str] = DEFAULT_FAMILIES, include_quality: bool = False
) -> tuple[RecordColumn, ...]:
    """The feature columns ``build_records`` writes for these families."""
    out = [
        RecordColumn(
            name,
            "feature",
            "float64",
            False,
            fam.description,
            fam.name,
            fam.normalisation,
        )
        for fam in (FEATURE_FAMILIES[f] for f in check_families(families))
        for name in fam.columns
    ]
    if include_quality:
        out += [
            RecordColumn(
                f"feat.{QUALITY_FAMILY}.{number}",
                "feature",
                "float64",
                True,
                f"copy of the QA column {number} (empty when not measured)",
                QUALITY_FAMILY,
                _QUALITY_NORMALISATION[number],
            )
            for number in QUALITY_CHECKS.values()
        ]
    return tuple(out)


class FeatureCollector:
    """Computes the features of every image ``check_dataset`` decodes, in the same pass.

        collector = FeatureCollector()
        qa = check_dataset(index, root, on_decoded=collector)
        records = build_records(index, qa, features=collector)

    Keeps one float64 vector per distinct image in memory (about 1.5 kB with the default
    families)."""

    def __init__(self, families: Iterable[str] = DEFAULT_FAMILIES) -> None:
        self.families: tuple[str, ...] = check_families(families)
        self._vectors: dict[str, FloatArray] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return feature_names(self.families)

    def __call__(self, image_id: str, bgr: npt.NDArray[np.uint8]) -> None:
        if image_id not in self._vectors:
            self._vectors[image_id] = feature_vector(bgr, self.families)

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, image_id: object) -> bool:
        return image_id in self._vectors

    def vector(self, image_id: str) -> FloatArray | None:
        return self._vectors.get(image_id)


# ---- the result -----------------------------------------------------------------------------


def _cell(value: Any, dtype: str) -> str:
    if value is None:
        return ""
    if dtype == "bool":
        return "true" if value else "false"
    if dtype == "float64":
        return repr(float(value))
    if dtype == "int64":
        return str(int(value))
    return escape_text(str(value))


def _parse(text: str, col: RecordColumn, line: int) -> Any:
    if text == "":
        if not col.nullable:
            raise InvalidParameterError(f"line {line}: {col.name} must not be empty")
        return None
    try:
        if col.dtype == "float64":
            value = float(text)
            if not np.isfinite(value):
                raise ValueError(text)
            return value
        if col.dtype == "int64":
            return int(text)
    except ValueError as exc:
        raise InvalidParameterError(f"line {line}: {col.name}: not a {col.dtype}") from exc
    if col.dtype == "bool":
        if text not in ("true", "false"):
            raise InvalidParameterError(f"line {line}: {col.name}: not true/false")
        return text == "true"
    return unescape_text(text)


@dataclass(frozen=True)
class ImageRecords:
    """The result of ``build_records``: ``columns`` (with roles) and one row per usable image
    (tuples in column order), sorted by relpath. ``excluded`` counts the images left out by
    status. Write it with ``write(folder)``; read it back with ``read_records``."""

    columns: tuple[RecordColumn, ...]
    rows: tuple[tuple[Any, ...], ...]
    index_fingerprint: str
    families: tuple[str, ...]
    include_quality_as_features: bool = False
    excluded: dict[str, int] = field(default_factory=dict, hash=False)
    index_truncated: bool = False
    qa_truncated: bool = False
    producer_version: str = __version__
    schema_version: str = RECORDS_SCHEMA_VERSION

    # ---- views ---------------------------------------------------------------------------

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def columns_with_role(self, role: str) -> tuple[str, ...]:
        """Names of the columns with this role (``ROLES``), in column order."""
        if role not in ROLES:
            raise InvalidParameterError(f"unknown role {role!r}; roles: {list(ROLES)}")
        return tuple(c.name for c in self.columns if c.role == role)

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """The model inputs: columns with role ``feature``."""
        return self.columns_with_role("feature")

    def column(self, name: str) -> tuple[Any, ...]:
        """All values of one column."""
        try:
            k = self.column_names.index(name)
        except ValueError:
            raise InvalidParameterError(f"no column {name!r}") from None
        return tuple(r[k] for r in self.rows)

    def feature_matrix(self) -> FloatArray:
        """Rows x feature columns as float64 (``nan`` where a value is empty)."""
        ks = [k for k, c in enumerate(self.columns) if c.role == "feature"]
        out: FloatArray = np.array(
            [[np.nan if r[k] is None else r[k] for k in ks] for r in self.rows],
            dtype=np.float64,
        ).reshape(len(self.rows), len(ks))
        return out

    def to_rows(self) -> list[dict[str, Any]]:
        """One dict per row, keys in column order."""
        names = self.column_names
        return [dict(zip(names, r, strict=True)) for r in self.rows]

    # ---- plain language ------------------------------------------------------------------

    def _count(self, name: str, predicate: Any) -> int:
        return sum(1 for v in self.column(name) if predicate(v))

    def caveats(self) -> tuple[Caveat, ...]:
        """Remarks about the records as a whole, most important first."""
        out: list[Caveat] = []
        n = len(self.rows)
        if not n:
            out.append(Caveat("records.empty", "No usable image: the records have no rows."))
        if self.index_truncated or self.qa_truncated:
            out.append(
                Caveat(
                    "records.incomplete",
                    "A limit stopped the index or the check: the records are INCOMPLETE.",
                )
            )
        if self.excluded:
            listed = ", ".join(f"{k} {v}" for k, v in self.excluded.items())
            out.append(
                Caveat(
                    "records.excluded",
                    f"{sum(self.excluded.values())} image(s) are not in the records ({listed}).",
                )
            )
        if not n:
            return tuple(out)
        leaks = self._count("leak", bool)
        if leaks:
            out.append(
                Caveat(
                    "records.leak",
                    f"{leaks} row(s) belong to a group with files in more than one split: "
                    "the split column leaks; split or cross-validate by group_id instead.",
                )
            )
        conflicts = self._count("label_conflict", bool)
        if conflicts:
            out.append(
                Caveat(
                    "records.label_conflict",
                    f"{conflicts} row(s) are identical or near-identical to images with "
                    "another label; their label is the first file's and may be wrong.",
                )
            )
        unlabelled = self._count("label", lambda v: v is None)
        if unlabelled:
            out.append(
                Caveat(
                    "records.unlabelled",
                    f"{unlabelled} row(s) have no label (empty target).",
                )
            )
        labels = {v for v in self.column("label") if v is not None}
        if len(labels) == 1:
            out.append(Caveat("records.single_label", "Only one label: nothing to classify."))
        groups = len(set(self.column("group_id")))
        if groups < MIN_GROUPS:
            out.append(
                Caveat(
                    "records.few_groups",
                    f"Only {groups} group(s): grouped cross-validation needs at least as "
                    "many groups as folds.",
                )
            )
        if not self.feature_columns:
            out.append(Caveat("records.no_features", "No feature columns were requested."))
        if "size" in self.families:
            out.append(
                Caveat(
                    "records.size_features",
                    "Size features are included: when sizes differ by label for reasons "
                    "other than the content (devices, sources), a model learns the capture.",
                )
            )
        if self.include_quality_as_features:
            missing = sum(
                1
                for r in self.to_rows()
                if any(r[f"feat.{QUALITY_FAMILY}.{q}"] is None for q in QUALITY_CHECKS.values())
            )
            text = (
                "Quality numbers are features: they describe the capture (sharpness, light, "
                "noise), and a model can learn capture differences between labels."
            )
            if missing:
                text += f" {missing} row(s) have empty quality features (not measured)."
            out.append(Caveat("records.quality_features", text))
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        """Suggested actions (plain language)."""
        codes = {c.code for c in self.caveats()}
        steps: list[str] = []
        if "records.excluded" in codes:
            steps.append(
                "Fix or remove the images that were excluded (see the QA), then run again."
            )
        if self.rows:
            steps.append(
                "Train on the columns whose role is 'feature' (schema.json) and nothing "
                "else: image_id, relpath, split and the qa/meta columns identify or describe "
                "files and must never be model inputs."
            )
            steps.append(
                "Use label as the target and group_id as the group column (for example "
                "GroupKFold), so identical and near-identical images never straddle folds."
            )
        if "records.unlabelled" in codes:
            steps.append("Drop the rows without a label before training a classifier.")
        if "records.leak" in codes:
            steps.append("Do not use the split column as it is: re-split by group_id.")
        if "records.label_conflict" in codes:
            steps.append("Review the rows with label_conflict = true and fix their labels.")
        if self.rows:
            steps.append(
                "Filter rows on the qa columns (for example blur_verdict, low_detail) if "
                "you want; do not train on them."
            )
            steps.append(
                "These classical features (colour, texture, edges, HOG) are a baseline; "
                "learned embeddings from a pre-trained network are usually more accurate and "
                "are a separate optional extra, not in this version."
            )
        return tuple(steps)

    def summary(self) -> str:
        """A few plain-language lines: rows, columns by role, caveats, next steps."""
        roles = Counter(c.role for c in self.columns)
        dims = ", ".join(
            f"{f} {sum(1 for c in self.columns if c.family == f)}"
            for f in dict.fromkeys(c.family for c in self.columns if c.family)
        )
        lines = [
            f"Image records ({RECORDS_SCHEMA_ID} {self.schema_version})",
            f"Rows: {len(self.rows)} usable image(s); excluded: "
            + (", ".join(f"{k} {v}" for k, v in self.excluded.items()) or "none"),
            "Columns: " + ", ".join(f"{r} {roles[r]}" for r in ROLES if roles[r]),
            f"Features: {len(self.feature_columns)} ({dims or 'none'})",
        ]
        labels = Counter(v for v in self.column("label") if v is not None)
        if labels:
            lines.append("Labels: " + ", ".join(f"{k} {labels[k]}" for k in sorted(labels)))
        lines.append(f"Groups: {len(set(self.column('group_id')))}")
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

    def to_csv_bytes(self) -> bytes:
        """The CSV file (UTF-8, no BOM, ``\\n`` line ends, header row, ``CSV_DIALECT``)."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(self.column_names)
        dtypes = [c.dtype for c in self.columns]
        for r in self.rows:
            writer.writerow([_cell(v, t) for v, t in zip(r, dtypes, strict=True)])
        return buf.getvalue().encode("utf-8")

    def sidecar(self, *, parquet: bool = False) -> dict[str, Any]:
        """The ``schema.json`` content (validated by ``validate_records_schema``)."""
        data = self.to_csv_bytes()
        families: list[dict[str, Any]] = []
        for name in dict.fromkeys(c.family for c in self.columns if c.family):
            cols = [c for c in self.columns if c.family == name]
            families.append(
                {
                    "name": name,
                    "dims": len(cols),
                    "description": cols[0].description
                    if name != QUALITY_FAMILY
                    else "quality numbers of the QA (blur, exposure, glare, noise) as features",
                    "normalisation": cols[0].normalisation
                    if name != QUALITY_FAMILY
                    else "as the QA columns (see each column)",
                }
            )
        return {
            "schema": RECORDS_SCHEMA_ID,
            "schema_version": self.schema_version,
            "producer": {"name": "aiimagekit", "version": self.producer_version},
            "index_fingerprint": self.index_fingerprint,
            "rows": len(self.rows),
            "files": {
                "csv": {
                    "name": CSV_NAME,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                },
                "parquet": PARQUET_NAME if parquet else None,
            },
            "csv": CSV_DIALECT,
            "columns": [c.to_dict() for c in self.columns],
            "feature_families": families,
            "settings": {
                "features": list(self.families),
                "include_quality_as_features": self.include_quality_as_features,
            },
            "excluded": dict(self.excluded),
            "index_truncated": self.index_truncated,
            "qa_truncated": self.qa_truncated,
            "caveats": [c.to_dict() for c in self.caveats()],
            "next_steps": list(self.next_steps()),
        }

    def write(self, folder: str | os.PathLike[str], *, parquet: bool = False) -> None:
        """Write ``records.csv`` and ``schema.json`` (and ``records.parquet`` with
        ``parquet=True``, which needs the optional ``pyarrow`` package) into ``folder``
        (created if missing). The same records give the same bytes."""
        pa = None
        if parquet:
            try:
                pa = importlib.import_module("pyarrow")
                pq = importlib.import_module("pyarrow.parquet")
            except ImportError:
                raise InvalidParameterError(
                    "parquet=True needs the optional pyarrow package; the CSV needs nothing"
                ) from None
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, CSV_NAME), "wb") as fh:
            fh.write(self.to_csv_bytes())
        if pa is not None:
            types = {
                "string": pa.string(),
                "float64": pa.float64(),
                "int64": pa.int64(),
                "bool": pa.bool_(),
            }
            table = pa.table(
                {
                    c.name: pa.array(list(self.column(c.name)), type=types[c.dtype])
                    for c in self.columns
                }
            )
            pq.write_table(table, os.path.join(folder, PARQUET_NAME))
        text = json.dumps(
            self.sidecar(parquet=pa is not None),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        with open(os.path.join(folder, SIDECAR_NAME), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")


# ---- building ---------------------------------------------------------------------------------


def _quality_row(img: QAImage) -> list[Any]:
    return [getattr(img, q) for q in QUALITY_CHECKS.values()]


def build_records(
    index: DatasetIndex,
    qa: DatasetQA,
    *,
    features: Iterable[str] | FeatureCollector = DEFAULT_FAMILIES,
    include_quality_as_features: bool = False,
    root: str | os.PathLike[str] | None = None,
    load_limits: LoadLimits | None = None,
) -> ImageRecords:
    """One row per distinct usable image (QA status ``ok``) of ``index``, joined with
    ``qa`` on ``image_id``.

    ``features``: the feature families to compute (``aiimagekit.features.FEATURE_FAMILIES``;
    default colour, texture, edges, HOG) or the ``FeatureCollector`` passed to
    ``check_dataset(on_decoded=...)``, which already holds them (no second decode). Images
    it does not hold are decoded again from ``root`` if given (their SHA-256 is checked
    again; a failure excludes the image); otherwise that is an error.
    ``include_quality_as_features``: also copy the four quality numbers into feature columns
    ``feat.quality.*`` (off by default: they describe the capture, not the content).

    Raises ``InvalidParameterError`` when ``qa`` was not built on ``index`` (different
    ``index_fingerprint``), for unknown families, or when features are missing.
    """
    if not isinstance(index, DatasetIndex):
        raise InvalidParameterError("index must be a DatasetIndex (see index_dataset)")
    if not isinstance(qa, DatasetQA):
        raise InvalidParameterError("qa must be a DatasetQA (see check_dataset)")
    if qa.index_fingerprint != index_fingerprint(index):
        raise InvalidParameterError(
            "the QA was not built on this index (index_fingerprint differs): run "
            "check_dataset on this index, or load the index the QA was made from"
        )
    collector: FeatureCollector | None = None
    if isinstance(features, FeatureCollector):
        collector, families = features, features.families
    else:
        families = check_families(features)
    if include_quality_as_features and qa.settings.get("quality") is False:
        raise InvalidParameterError(
            "include_quality_as_features needs quality numbers: run check_dataset with quality=True"
        )
    llim = load_limits or LoadLimits()
    root_real = None if root is None else os.path.realpath(os.fspath(root))

    files_of: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in index.records:
        if r.ok and r.image_id is not None:
            files_of[r.image_id].append(r)
    usable = [i for i in qa.images if i.usable]
    group_splits: dict[str, set[str]] = defaultdict(set)
    cluster_labels: dict[str, set[str]] = defaultdict(set)
    for img in usable:
        for r in files_of[img.image_id]:
            if r.split is not None:
                group_splits[img.group_id or ""].add(r.split)
            if r.label is not None:
                cluster_labels[img.cluster_id or ""].add(r.label)

    excluded = Counter(i.status for i in qa.images if not i.usable)
    n_feat = len(feature_names(families))
    rows: list[tuple[Any, ...]] = []
    missing = 0
    for img in usable:
        vec: FloatArray = np.zeros(0)
        if n_feat:
            got = collector.vector(img.image_id) if collector is not None else None
            if got is None and root_real is not None:
                status, _, loaded = read_and_decode(root_real, img.relpath, img.image_id, llim)
                if loaded is None:
                    excluded[f"recheck_{status}"] += 1
                    continue
                got = feature_vector(loaded.bgr, families)
            if got is None:
                missing += 1
                continue
            vec = got
        first = next(r for r in files_of[img.image_id] if r.relpath == img.relpath)
        rows.append(
            (
                img.image_id,
                img.relpath,
                first.label,
                first.split,
                img.group_id,
                *(float(v) for v in vec),
                *(_quality_row(img) if include_quality_as_features else ()),
                img.status,
                img.n_files,
                img.format,
                img.mode,
                img.width,
                img.height,
                img.phash,
                bool(img.low_detail),
                img.cluster_id,
                len(group_splits[img.group_id or ""]) > 1,
                len(cluster_labels[img.cluster_id or ""]) > 1,
                img.blur_score,
                img.blur_verdict,
                img.exposure_mean_luma,
                img.exposure_status,
                img.exposure_verdict,
                img.glare_fraction,
                img.glare_verdict,
                img.noise_sigma,
                img.noise_verdict,
            )
        )
    if missing:
        raise InvalidParameterError(
            f"features of {missing} image(s) are missing: pass the FeatureCollector given to "
            "check_dataset(on_decoded=...), or root= to decode the images again"
        )
    columns = (
        *KEY_COLUMNS,
        *feature_columns(families, include_quality_as_features),
        *QA_COLUMNS,
    )
    return ImageRecords(
        columns=columns,
        rows=tuple(rows),
        index_fingerprint=qa.index_fingerprint,
        families=families,
        include_quality_as_features=include_quality_as_features,
        excluded={k: excluded[k] for k in sorted(excluded)},
        index_truncated=index.truncated,
        qa_truncated=qa.truncated,
    )


# ---- reading ----------------------------------------------------------------------------------


def _sidecar_path(path: str | os.PathLike[str]) -> str:
    p = os.fspath(path)
    if os.path.isdir(p):
        return os.path.join(p, SIDECAR_NAME)
    if os.path.basename(p) == CSV_NAME:
        return os.path.join(os.path.dirname(p), SIDECAR_NAME)
    return p


def read_records(path: str | os.PathLike[str]) -> ImageRecords:
    """Read records written by ``ImageRecords.write``: ``path`` is the folder, its
    ``schema.json`` or its ``records.csv``. The sidecar is validated, the CSV must have the
    SHA-256 the sidecar names and the columns it lists; values get their dtypes back and
    escaped text is unescaped, so ``read_records(folder) == records``."""
    from .records_schema import validate_records_schema

    side = _sidecar_path(path)
    try:
        with open(side, encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidParameterError(f"cannot read {SIDECAR_NAME}: {exc}") from exc
    errors = validate_records_schema(meta)
    if errors:
        raise InvalidParameterError("not a valid records schema: " + "; ".join(errors[:5]))
    csv_meta = meta["files"]["csv"]
    with open(os.path.join(os.path.dirname(side), csv_meta["name"]), "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != csv_meta["sha256"]:
        raise InvalidParameterError("the CSV does not match its schema.json (SHA-256 differs)")
    columns = tuple(RecordColumn.from_dict(c) for c in meta["columns"])
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    header = next(reader, None)
    if header != [c.name for c in columns]:
        raise InvalidParameterError("the CSV header does not match the schema columns")
    rows = []
    for line, cells in enumerate(reader, 2):
        if len(cells) != len(columns):
            raise InvalidParameterError(f"line {line}: {len(cells)} cells, expected {len(columns)}")
        rows.append(tuple(_parse(t, c, line) for t, c in zip(cells, columns, strict=True)))
    if len(rows) != meta["rows"]:
        raise InvalidParameterError(
            f"the CSV has {len(rows)} rows, {SIDECAR_NAME} says {meta['rows']}"
        )
    settings = meta["settings"]
    return ImageRecords(
        columns=columns,
        rows=tuple(rows),
        index_fingerprint=meta["index_fingerprint"],
        families=tuple(settings["features"]),
        include_quality_as_features=bool(settings["include_quality_as_features"]),
        excluded={str(k): int(v) for k, v in meta["excluded"].items()},
        index_truncated=bool(meta["index_truncated"]),
        qa_truncated=bool(meta["qa_truncated"]),
        producer_version=meta["producer"]["version"],
        schema_version=meta["schema_version"],
    )
