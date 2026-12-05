"""RVI-003. The project's strict mypy settings do not report zero errors on this machine."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

root = Path("/home/mohammed/AIImageKit-review")
mypy = Path.home() / ".venvs/aiimagekit/bin/mypy"
proc = subprocess.run(
    [str(mypy), "--strict", "--warn-unreachable", "aiimagekit"],
    cwd=root,
    capture_output=True,
    text=True,
    check=False,
)
sys.stdout.write(proc.stdout)
sys.stderr.write(proc.stderr)
print("exit", proc.returncode)
raise SystemExit(proc.returncode)
