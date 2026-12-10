#!/usr/bin/env python3
"""Index a folder of images (labels, splits, SHA-256 ids, header facts); local only.

python tools/index_dataset.py <folder> [--manifest labels.csv] [--out index.jsonl] [--csv index.csv]

Prints the plain-language summary. Exit code 1 if any file is not usable or a limit
stopped the walk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aiimagekit.dataset import index_dataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--labels", default="auto", choices=["auto", "folders", "manifest", "none"])
    ap.add_argument("--splits", default="auto", choices=["auto", "folders", "none"])
    ap.add_argument("--out", type=Path, default=None, help="write the index as JSONL")
    ap.add_argument("--csv", type=Path, default=None, help="write the records as CSV")
    a = ap.parse_args()
    index = index_dataset(a.folder, labels=a.labels, splits=a.splits, manifest=a.manifest)
    print(index.summary())
    if a.out:
        index.to_jsonl(a.out)
    if a.csv:
        index.to_csv(a.csv)
    usable = len(index.ok_records) == len(index.records)
    return 0 if usable and not index.truncated else 1


if __name__ == "__main__":
    sys.exit(main())
