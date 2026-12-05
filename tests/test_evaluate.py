"""The real-data harness itself, exercised on generated files in a temp folder."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from aiimagekit.evaluate import dotted_get, evaluate_folder

from .synth import detailed_bgr


def test_harness_reports_expectations_and_errors(tmp_path: Path) -> None:
    cv2.imwrite(str(tmp_path / "sharp.png"), detailed_bgr(1, 256))
    cv2.imwrite(str(tmp_path / "blurred.png"), cv2.GaussianBlur(detailed_bgr(2, 256), (0, 0), 3))
    (tmp_path / "broken.jpg").write_bytes(b"\xff\xd8\xff garbage")
    (tmp_path / "sharp.expect.json").write_text(json.dumps({"quality.blur.verdict": "pass"}))
    (tmp_path / "blurred.expect.json").write_text(json.dumps({"quality.blur.verdict": "pass"}))
    out = tmp_path / "out"
    res = {r.name: r for r in evaluate_folder(tmp_path, out)}
    assert res["sharp.png"].ok
    assert not res["blurred.png"].ok  # the human expectation is wrong on purpose
    assert res["broken.jpg"].error is not None
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_images"] == 3
    assert summary["n_errors"] == 1
    assert summary["n_expectations_failed"] == 1


def test_dotted_get() -> None:
    d = {"a": {"b": [10, {"c": 3}]}}
    assert dotted_get(d, "a.b.1.c") == 3
    assert dotted_get(d, "a.b.0") == 10
    with pytest.raises(KeyError):
        dotted_get(d, "a.x")
