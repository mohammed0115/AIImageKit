"""The capability registry: one entry per public operation.

Each entry below is a *declaration*: the callable itself and only what the code cannot say
(which arguments are paths, images or earlier results; which stay at their defaults and
why; the output schema; limits; code families; side effects; the gate; privacy notes;
preconditions; an example). Names, defaults, required arguments, JSON types and
descriptions are read from the function (``introspect``), so the registry cannot drift
from the code: an argument with no JSON form that is neither declared nor hidden stops the
registry from building.

``PUBLIC_MODULES`` lists the modules whose public functions must each have an entry or a
reason in ``NOT_CAPABILITIES`` (a test fails otherwise).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from .. import evaluate as _evaluate
from ..analyze import analyze
from ..context.schema import SCHEMA_ID as VC_ID
from ..context.schema import SCHEMA_VERSION as VC_VERSION
from ..core.exceptions import ERROR_CODES
from ..core.limits import LoadLimits
from ..dataset import (
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    SCHEMA_ID,
    SCHEMA_VERSION,
    ImageRecords,
    IndexLimits,
    QALimits,
    build_records,
    check_dataset,
    index_dataset,
    read_records,
)
from ..features import FEATURE_FAMILIES, extract_features
from ..io import load_image, save_clean
from ..quality import QualityThresholds, assess_quality
from .introspect import (
    STEP_SCHEMA,
    CapabilityDeclarationError,
    dataclass_defaults,
    param_specs,
    summary_text,
)
from .types import Capability, ParamKind, ParamSpec, SideEffect

__all__ = ["NOT_CAPABILITIES", "PUBLIC_MODULES", "build_capabilities"]

K, S = ParamKind, SideEffect

#: Modules whose every public function needs an entry here or in ``NOT_CAPABILITIES``.
PUBLIC_MODULES: tuple[str, ...] = (
    "aiimagekit",
    "aiimagekit.dataset",
    "aiimagekit.features",
    "aiimagekit.evaluate",
)

#: Public functions that are not capabilities, with the reason.
NOT_CAPABILITIES: dict[str, str] = {
    "aiimagekit.delta_e_2000": "an array helper (CIELAB arrays in, numbers out), not an operation",
    "aiimagekit.estimate_illuminant": (
        "an array-level step; an agent reaches it through image.analyze (white balance)"
    ),
    "aiimagekit.white_balance": (
        "an array-level step; an agent reaches it through image.analyze (white balance)"
    ),
    "aiimagekit.strip_metadata": "returns encoded bytes; image.clean_copy writes the same file",
    "aiimagekit.validate_context": "a validator readers use on a stored result",
    "aiimagekit.dataset.hamming": "an integer helper of the near-duplicate search",
    "aiimagekit.dataset.perceptual_hash": "an array helper used by image.dataset.check",
    "aiimagekit.dataset.index_fingerprint": "a hash helper that ties a check to its index",
    "aiimagekit.dataset.validate_index": "a validator readers use on a stored result",
    "aiimagekit.dataset.validate_qa": "a validator readers use on a stored result",
    "aiimagekit.dataset.validate_records_schema": "a validator readers use on a stored result",
    "aiimagekit.features.check_families": "an argument validator",
    "aiimagekit.features.feature_names": "the column names of a family set (no image involved)",
    "aiimagekit.features.feature_vector": "the array form of image.features",
    "aiimagekit.evaluate.dotted_get": "a dictionary helper",
    "aiimagekit.evaluate.list_images": "a folder listing helper used by image.evaluate_folder",
}

_CONFIG = (
    "a configuration object with regions, marker layouts and charts; calls through the "
    "registry use the defaults (use the Python API to set it)"
)
_HOOK = "a callback is code, not data"
_PRIVATE_FOLDER = "reads every image file of a whole folder, which may hold private photos"
_WRITES = "writes files"
_META = (
    "Identifying metadata (EXIF, GPS, XMP, IPTC, comments) is reported as kinds and flags "
    "only; values are never read or returned."
)
_NO_PATHS = "Results hold paths relative to the root only; no absolute paths, times or user names."
_LOAD_ERRORS = ("load.failed", "load.unsupported_format", "limit.image_too_large")


def _limits(*classes: type) -> dict[str, dict[str, Any]]:
    return {c.__name__: dataclass_defaults(c) for c in classes}


@dataclass(frozen=True)
class _Decl:
    id: str
    function: Callable[..., Any]
    output_type: str
    output_schema: str | None = None
    output_version: str | None = None
    output_pointer: str = ""
    kinds: Mapping[str, str | tuple[str, str]] = field(default_factory=dict)
    hidden: Mapping[str, str] = field(default_factory=dict)
    enums: Mapping[str, Sequence[str]] = field(default_factory=dict)
    descriptions: Mapping[str, str] = field(default_factory=dict)
    limits: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    codes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    side_effects: tuple[str, ...] = ()
    gate: str = ""
    privacy: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    example: Mapping[str, Any] = field(default_factory=dict)
    extra: str | None = None
    param_extras: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    #: For a method: (name of the STEP argument holding the object, its type name).
    bound: tuple[str, str] | None = None


def _declarations() -> list[_Decl]:
    families = tuple(FEATURE_FAMILIES)
    return [
        _Decl(
            "image.load",
            load_image,
            "LoadedImage",
            output_pointer=f"{VC_ID}#/image/source",
            kinds={"source": K.IMAGE},
            descriptions={
                "apply_exif_orientation": "turn the pixels upright by the EXIF orientation tag",
                "convert_to_srgb": "convert with the embedded ICC profile to sRGB",
            },
            limits=_limits(LoadLimits),
            errors=_LOAD_ERRORS,
            side_effects=(S.READS_FILE,),
            privacy=(_META,),
            example={"source": "photo.jpg"},
        ),
        _Decl(
            "image.analyze",
            analyze,
            "VisualContext",
            VC_ID,
            VC_VERSION,
            kinds={"source": K.IMAGE},
            hidden={"config": _CONFIG},
            limits=_limits(LoadLimits, QualityThresholds),
            codes=("quality.*", "geometry.*", "color.*", "input.*"),
            errors=(*_LOAD_ERRORS, "input.invalid_parameter"),
            side_effects=(S.READS_FILE,),
            privacy=(_META,),
            example={"source": "photo.jpg"},
        ),
        _Decl(
            "image.quality",
            assess_quality,
            "QualityReport",
            output_pointer=f"{VC_ID}#/quality",
            kinds={"image": K.IMAGE_PIXELS},
            descriptions={
                "glare_region": "limit the glare check to (x, y, width, height) in pixels",
                "blur_region": "measure blur in (x, y, width, height) in pixels",
            },
            limits=_limits(LoadLimits, QualityThresholds),
            codes=("quality.*",),
            errors=(*_LOAD_ERRORS, "input.invalid_image", "input.invalid_parameter"),
            side_effects=(S.READS_FILE,),
            privacy=("Only pixels are used; metadata is not read.",),
            example={"image": "photo.jpg"},
        ),
        _Decl(
            "image.features",
            extract_features,
            "dict[str, float]",
            kinds={"image": K.IMAGE_PIXELS},
            enums={"families": families},
            descriptions={"families": "feature families to compute (default: all but size)"},
            limits=_limits(LoadLimits),
            errors=(*_LOAD_ERRORS, "input.invalid_parameter"),
            side_effects=(S.READS_FILE,),
            privacy=("Only pixels are used; metadata is not read.",),
            preconditions=(
                "classical features (colour, texture, edges, HOG) are a baseline, not "
                "learned embeddings",
            ),
            example={"image": "photo.jpg", "families": ["color", "edges"]},
        ),
        _Decl(
            "image.evaluate",
            _evaluate.evaluate_image,
            "ImageResult",
            output_pointer=f"{VC_ID} (in 'context')",
            kinds={"path": K.IMAGE},
            hidden={"config": _CONFIG},
            descriptions={
                "path": "path to one image file; an optional '<name>.expect.json' next to it "
                "holds the values a person expects"
            },
            limits=_limits(LoadLimits),
            codes=("quality.*", "geometry.*", "color.*", "input.*"),
            side_effects=(S.READS_FILE,),
            privacy=(_META,),
            example={"path": "photo.jpg"},
        ),
        _Decl(
            "image.evaluate_folder",
            _evaluate.evaluate_folder,
            "list[ImageResult]",
            output_pointer=f"{VC_ID} (one per image, in 'context')",
            kinds={"folder": K.FOLDER, "out": K.OUT_FOLDER},
            hidden={"config": _CONFIG},
            descriptions={
                "folder": "folder of images (not searched recursively)",
                "out": "folder for one JSON result per image and summary.json (optional)",
            },
            limits=_limits(LoadLimits),
            codes=("quality.*", "geometry.*", "color.*", "input.*"),
            side_effects=(S.READS_FOLDER, S.WRITES_FILES),
            gate=f"{_PRIVATE_FOLDER}, and {_WRITES} when 'out' is given",
            privacy=(_META,),
            example={"folder": "photos", "out": "results"},
        ),
        _Decl(
            "image.clean_copy",
            save_clean,
            "CleanImage",
            kinds={"source": K.IMAGE, "dest": K.OUT_FILE},
            enums={"format": ("JPEG", "PNG", "WEBP", "TIFF")},
            descriptions={
                "format": "output format (default: from the file suffix, else the source's)",
                "keep_icc": "keep an RGB ICC colour profile (pixels are not converted)",
                "quality": "JPEG quality 1-100 (WEBP is written lossless)",
            },
            limits=_limits(LoadLimits),
            errors=_LOAD_ERRORS,
            side_effects=(S.READS_FILE, S.WRITES_FILES),
            gate=f"{_WRITES} (an image copy without metadata)",
            privacy=(
                "The copy has no EXIF, GPS, XMP, IPTC, comment or text metadata; the ICC "
                "colour profile is kept unless keep_icc is false.",
            ),
            example={"source": "photo.jpg", "dest": "clean.jpg"},
        ),
        _Decl(
            "image.dataset.index",
            index_dataset,
            "DatasetIndex",
            SCHEMA_ID,
            SCHEMA_VERSION,
            kinds={"root": K.FOLDER, "manifest": K.FILE},
            descriptions={
                "follow_symlinks": "follow symbolic links that stay inside the root",
                "extensions": "file extensions to index (default: the supported image ones)",
                "read_headers": "read each header for format, size and mode (no pixel decode)",
            },
            limits=_limits(IndexLimits, LoadLimits),
            codes=("dataset.*", "file.*", "walk.*", "manifest.*"),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FOLDER,),
            gate=_PRIVATE_FOLDER,
            privacy=(_NO_PATHS, "Headers are read for size and format; pixels are not decoded."),
            example={"root": "images"},
        ),
        _Decl(
            "image.dataset.check",
            check_dataset,
            "DatasetQA",
            QA_SCHEMA_ID,
            QA_SCHEMA_VERSION,
            kinds={"index": (K.STEP, "DatasetIndex"), "root": K.FOLDER},
            hidden={"quality_thresholds": _CONFIG, "on_decoded": _HOOK},
            descriptions={
                "quality": "also run the quality checks (blur, exposure, glare, noise); false "
                "is several times faster"
            },
            limits=_limits(QALimits, LoadLimits, QualityThresholds),
            codes=("qa.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FOLDER,),
            gate=f"decodes every image of the folder; {_PRIVATE_FOLDER}",
            privacy=(_NO_PATHS, "Only pixels are used; metadata values are not read."),
            preconditions=("'root' is the folder the index was built from",),
            example={"index": {"$step": "index"}, "root": "images"},
        ),
        _Decl(
            "image.dataset.records.build",
            build_records,
            "ImageRecords",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={
                "index": (K.STEP, "DatasetIndex"),
                "qa": (K.STEP, "DatasetQA"),
                "root": K.FOLDER,
            },
            enums={"features": families},
            descriptions={
                "features": "feature families to compute (the Python API also takes the "
                "FeatureCollector passed to check_dataset, which avoids a second decode)",
                "root": "the folder the index was built from; needed here to compute the "
                "features (each image is decoded again and its SHA-256 re-checked)",
            },
            limits=_limits(LoadLimits),
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FOLDER,),
            gate=f"decodes every usable image of the folder again; {_PRIVATE_FOLDER}",
            privacy=(_NO_PATHS,),
            preconditions=(
                "'qa' was built on 'index' (same index_fingerprint)",
                "'root' is given (or a FeatureCollector through the Python API)",
                "train on the columns with role 'feature' only; use 'group_id' as the group column",
            ),
            example={
                "index": {"$step": "index"},
                "qa": {"$step": "qa"},
                "root": "images",
                "features": ["color", "texture", "edges", "hog"],
            },
        ),
        _Decl(
            "image.dataset.records.read",
            read_records,
            "ImageRecords",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={"path": K.FILE},
            descriptions={"path": "the records folder, its schema.json or its records.csv"},
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FILE,),
            privacy=("Reads a feature table and its sidecar; no image is opened.",),
            example={"path": "records"},
        ),
        _Decl(
            "image.dataset.records.write",
            ImageRecords.write,
            "None",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={"folder": K.OUT_FOLDER},
            descriptions={
                "parquet": "also write records.parquet (needs the optional pyarrow package)"
            },
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.WRITES_FILES,),
            gate=f"{_WRITES} (records.csv, schema.json and optionally records.parquet)",
            privacy=(_NO_PATHS,),
            example={"records": {"$step": "records"}, "folder": "records"},
            param_extras={"parquet": {"true": "parquet"}},
            bound=("records", "ImageRecords"),
        ),
    ]


def _build(decl: _Decl) -> Capability:
    fn = decl.function
    params = param_specs(
        fn,
        decl.kinds,
        decl.hidden,
        decl.enums,
        decl.descriptions,
        skip_first=decl.bound is not None,
    )
    if decl.bound is not None:
        name, type_name = decl.bound
        text = f'the {type_name} to call this on, from an earlier call: {{"$step": "<name>"}}'
        self_param = ParamSpec(
            name, ParamKind.STEP, {**STEP_SCHEMA, "description": text}, True, text, type_name
        )
        params = (self_param, *params)
    unknown = [e for e in decl.errors if e not in ERROR_CODES]
    if unknown:
        raise CapabilityDeclarationError(f"{decl.id}: unknown error codes {unknown}")
    if not summary_text(fn):
        raise CapabilityDeclarationError(f"{decl.id}: the function has no docstring summary")
    if not decl.example:
        raise CapabilityDeclarationError(f"{decl.id}: needs an example")
    return Capability(
        id=decl.id,
        engine=decl.id.split(".")[1],
        function=f"{fn.__module__}.{fn.__qualname__}",
        summary=summary_text(fn),
        params=params,
        hidden=dict(decl.hidden),
        output_type=decl.output_type,
        output_schema=decl.output_schema,
        output_version=decl.output_version,
        output_pointer=decl.output_pointer,
        limits={k: dict(v) for k, v in decl.limits.items()},
        codes=decl.codes,
        errors=decl.errors,
        side_effects=decl.side_effects,
        gated=bool(decl.gate),
        gate_reason=decl.gate,
        privacy=decl.privacy,
        preconditions=decl.preconditions,
        example=dict(decl.example),
        extra=decl.extra,
        param_extras={k: dict(v) for k, v in decl.param_extras.items()},
        bound_to=decl.bound[0] if decl.bound else "",
        call=fn,
    )


@lru_cache(maxsize=1)
def build_capabilities() -> tuple[Capability, ...]:
    """Every capability, sorted by id. ``CapabilityDeclarationError`` on a defect."""
    caps = sorted((_build(d) for d in _declarations()), key=lambda c: c.id)
    ids = [c.id for c in caps]
    if len(set(ids)) != len(ids):
        raise CapabilityDeclarationError("duplicate capability ids")
    return tuple(caps)
