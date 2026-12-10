"""Dataset level: index a folder of images, check it (decode, near-duplicates, leakage), then
turn it into a table of image features with column roles (records).

Not imported by ``import aiimagekit``; use ``from aiimagekit.dataset import index_dataset``.

    from aiimagekit.dataset import check_dataset, index_dataset

    index = index_dataset("images/")
    print(index.summary())
    index.to_jsonl("index.jsonl")
    qa = check_dataset(index, "images/")
    print(qa.summary())
    qa.to_jsonl("qa.jsonl")

    collector = FeatureCollector()  # features from the same decode pass
    qa = check_dataset(index, "images/", on_decoded=collector)
    records = build_records(index, qa, features=collector)
    records.write("records/")  # records.csv + schema.json (column roles)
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
from .phash import PerceptualHash, hamming, perceptual_hash
from .qa import (
    DEFAULT_HAMMING_THRESHOLD,
    MAX_HAMMING_THRESHOLD,
    DecodedHook,
    QALimits,
    check_dataset,
    index_fingerprint,
)
from .qa_model import (
    LINKS,
    QA_IMAGE_FIELDS,
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    QA_STATUSES,
    ClassStats,
    DatasetQA,
    LabelConflict,
    LeakGroup,
    QAImage,
)
from .qa_schema import QA_JSON_SCHEMA, validate_qa
from .records import (
    DTYPES,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    ROLES,
    FeatureCollector,
    ImageRecords,
    RecordColumn,
    build_records,
    read_records,
)
from .records_schema import RECORDS_SIDECAR_SCHEMA, validate_records_schema
from .schema import JSON_SCHEMA, validate_index

__all__ = [
    "DEFAULT_EXTENSIONS",
    "DEFAULT_HAMMING_THRESHOLD",
    "DTYPES",
    "EXTENSION_FORMATS",
    "JSON_SCHEMA",
    "LAYOUTS",
    "LINKS",
    "MAX_HAMMING_THRESHOLD",
    "PROBLEM_CODES",
    "QA_IMAGE_FIELDS",
    "QA_JSON_SCHEMA",
    "QA_SCHEMA_ID",
    "QA_SCHEMA_VERSION",
    "QA_STATUSES",
    "RECORDS_SCHEMA_ID",
    "RECORDS_SCHEMA_VERSION",
    "RECORDS_SIDECAR_SCHEMA",
    "RECORD_FIELDS",
    "ROLES",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "SPLIT_ALIASES",
    "STATUSES",
    "Caveat",
    "ClassStats",
    "DatasetIndex",
    "DatasetQA",
    "DecodedHook",
    "FeatureCollector",
    "ImageRecord",
    "ImageRecords",
    "IndexLimits",
    "IndexProblem",
    "LabelConflict",
    "LeakGroup",
    "PerceptualHash",
    "QAImage",
    "QALimits",
    "RecordColumn",
    "WalkStats",
    "build_records",
    "check_dataset",
    "hamming",
    "index_dataset",
    "index_fingerprint",
    "perceptual_hash",
    "read_records",
    "validate_index",
    "validate_qa",
    "validate_records_schema",
]
