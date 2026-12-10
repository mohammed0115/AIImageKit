#!/usr/bin/env python3
"""Check a folder of images (decode, near-duplicates, leakage, balance, quality); local only.

python tools/check_dataset.py <folder> [--manifest labels.csv] [--index index.jsonl]
    [--threshold 8] [--no-quality] [--out qa.jsonl] [--index-out index.jsonl]

Indexes the folder (or reads ``--index``, written by tools/index_dataset.py for the same
folder), checks it and prints the plain-language summary. Exit code 1 if an image cannot be
used, a limit was reached, or images leak between splits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aiimagekit.dataset import DatasetIndex, check_dataset, index_dataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--labels", default="auto", choices=["auto", "folders", "manifest", "none"])
    ap.add_argument("--splits", default="auto", choices=["auto", "folders", "none"])
    ap.add_argument("--index", type=Path, default=None, help="read this index (JSONL)")
    ap.add_argument("--threshold", type=int, default=8, help="Hamming threshold (0-24)")
    ap.add_argument("--no-quality", action="store_true", help="skip the quality checks")
    ap.add_argument("--out", type=Path, default=None, help="write the QA as JSONL")
    ap.add_argument("--index-out", type=Path, default=None, help="write the index as JSONL")
    a = ap.parse_args()
    if a.index is not None:
        index = DatasetIndex.from_jsonl(a.index)
    else:
        index = index_dataset(a.folder, labels=a.labels, splits=a.splits, manifest=a.manifest)
    if a.index_out:
        index.to_jsonl(a.index_out)
    qa = check_dataset(index, a.folder, hamming_threshold=a.threshold, quality=not a.no_quality)
    print(qa.summary())
    if a.out:
        qa.to_jsonl(a.out)
    clean = (
        len(qa.usable_images) == len(qa.images)
        and bool(index.records)
        and len(index.ok_records) == len(index.records)
    )
    return 0 if clean and not qa.truncated and not index.truncated and not qa.leaks_total else 1


if __name__ == "__main__":
    sys.exit(main())
