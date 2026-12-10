#!/usr/bin/env python3
"""Turn a folder of images into a table of image features with column roles; local only.

python tools/build_records.py <folder> --out records/ [--manifest labels.csv]
    [--features color,texture,edges,hog] [--quality-features] [--threshold 8]
    [--no-quality] [--parquet] [--qa-out qa.jsonl] [--index-out index.jsonl]

Indexes the folder, checks it (decoding each distinct image once and computing the features
in the same pass) and writes ``records.csv`` + ``schema.json`` (+ ``records.parquet`` with
``--parquet``, which needs pyarrow) into ``--out``. Prints the plain-language summary. Exit
code 1 if an image was excluded, a limit was reached, images leak between splits or there
are no rows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aiimagekit.dataset import FeatureCollector, build_records, check_dataset, index_dataset
from aiimagekit.features import DEFAULT_FAMILIES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="folder for the records files")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--labels", default="auto", choices=["auto", "folders", "manifest", "none"])
    ap.add_argument("--splits", default="auto", choices=["auto", "folders", "none"])
    ap.add_argument(
        "--features",
        default=",".join(DEFAULT_FAMILIES),
        help="comma-separated families (color, texture, edges, hog, size); '' for none",
    )
    ap.add_argument("--quality-features", action="store_true", help="quality numbers as features")
    ap.add_argument("--threshold", type=int, default=8, help="Hamming threshold (0-24)")
    ap.add_argument("--no-quality", action="store_true", help="skip the quality checks")
    ap.add_argument("--parquet", action="store_true", help="also write Parquet (needs pyarrow)")
    ap.add_argument("--qa-out", type=Path, default=None, help="write the QA as JSONL")
    ap.add_argument("--index-out", type=Path, default=None, help="write the index as JSONL")
    a = ap.parse_args()
    families = [f.strip() for f in a.features.split(",") if f.strip()]
    collector = FeatureCollector(families)
    index = index_dataset(a.folder, labels=a.labels, splits=a.splits, manifest=a.manifest)
    if a.index_out:
        index.to_jsonl(a.index_out)
    qa = check_dataset(
        index,
        a.folder,
        hamming_threshold=a.threshold,
        quality=not a.no_quality,
        on_decoded=collector,
    )
    if a.qa_out:
        qa.to_jsonl(a.qa_out)
    records = build_records(
        index, qa, features=collector, include_quality_as_features=a.quality_features
    )
    records.write(a.out, parquet=a.parquet)
    print(records.summary())
    clean = (
        bool(records.rows) and not records.excluded and len(index.ok_records) == len(index.records)
    )
    truncated = records.index_truncated or records.qa_truncated
    return 0 if clean and not truncated and not qa.leaks_total else 1


if __name__ == "__main__":
    sys.exit(main())
