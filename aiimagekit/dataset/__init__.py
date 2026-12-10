"""Dataset level: index a folder of images (labels, splits, SHA-256 ids, header facts).

Not imported by ``import aiimagekit``; use ``from aiimagekit.dataset import index_dataset``.

    from aiimagekit.dataset import index_dataset

    index = index_dataset("images/")
    print(index.summary())
    index.to_jsonl("index.jsonl")
"""

from .indexer import (
    DEFAULT_EXTENSIONS,
    EXTENSION_FORMATS,
    SPLIT_ALIASES,
    IndexLimits,
    index_dataset,
)
from .model import (
    LAYOUTS,
    PROBLEM_CODES,
    RECORD_FIELDS,
    SCHEMA_ID,
    SCHEMA_VERSION,
    STATUSES,
    Caveat,
    DatasetIndex,
    ImageRecord,
    IndexProblem,
    WalkStats,
)
from .schema import JSON_SCHEMA, validate_index

__all__ = [
    "DEFAULT_EXTENSIONS",
    "EXTENSION_FORMATS",
    "JSON_SCHEMA",
    "LAYOUTS",
    "PROBLEM_CODES",
    "RECORD_FIELDS",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "SPLIT_ALIASES",
    "STATUSES",
    "Caveat",
    "DatasetIndex",
    "ImageRecord",
    "IndexLimits",
    "IndexProblem",
    "WalkStats",
    "index_dataset",
    "validate_index",
]
