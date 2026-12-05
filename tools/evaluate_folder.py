#!/usr/bin/env python3
"""Run AIImageKit over a folder of real photos (local only, nothing is uploaded).

~/.venvs/aiimagekit/bin/python tools/evaluate_folder.py <photo_folder> --out eval_out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aiimagekit.evaluate import evaluate_folder


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=Path("eval_out"))
    a = ap.parse_args()
    results = evaluate_folder(a.folder, a.out)
    for r in results:
        verdict = r.error or (r.context or {}).get("verdict")
        failed = [c[0] for c in r.checks if not c[3]]
        print(f"{r.name}: {verdict}" + (f"  EXPECTATION MISMATCH {failed}" if failed else ""))
    print(f"{len(results)} image(s); results in {a.out.resolve()}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
