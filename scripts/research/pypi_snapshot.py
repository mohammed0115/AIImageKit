"""Snapshot PyPI metadata (latest version, upload date, declared licence, requires-python,
CPython wheel tags) for the packages studied in docs/research. Read-only; stdlib only.

Usage: python -I scripts/research/pypi_snapshot.py OUT.json
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

PACKAGES = [
    # core / IO / colour
    "numpy", "scipy", "pillow", "pillow-heif", "opencv-python-headless",
    "opencv-contrib-python-headless", "scikit-image", "imageio", "imageio-ffmpeg", "tifffile",
    "pyvips", "colour-science", "opencolorio", "rawpy", "imagehash", "pypdfium2", "pymupdf",
    "pdf2image", "defusedxml", "filetype", "python-magic",
    # ML runtimes / detection / segmentation
    "torch", "torchvision", "timm", "onnx", "onnxruntime", "openvino", "ultralytics", "rfdetr",
    "segment-anything", "sam2", "sam3", "transformers", "safetensors", "huggingface-hub", "kornia",
    # OCR / documents
    "paddleocr", "paddlepaddle", "pytesseract", "tesserocr", "easyocr", "python-doctr",
    "layoutparser", "kraken", "surya-ocr", "marker-pdf", "docling", "ocrmypdf", "python-bidi",
    "arabic-reshaper", "olmocr",
    # similarity / datasets
    "open-clip-torch", "faiss-cpu", "hnswlib", "usearch", "imagededup", "fiftyone",
    "albumentations", "albumentationsx", "cleanvision", "cleanlab", "pyiqa", "piq",
    "supervision", "imgaug",
    # research-only medical
    "monai", "simpleitk", "pydicom",
    # names
    "aiimagekit", "aidimagekit", "aidatasetkit",
]


def fetch(name: str) -> dict[str, object]:
    url = f"https://pypi.org/pypi/{name}/json"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=25) as r:  # noqa: S310 - fixed https host
                d = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"name": name, "status": 404}
            err = f"HTTP {e.code}"
        except Exception as e:  # network flakiness
            err = repr(e)
        time.sleep(2 + attempt * 2)
    else:
        return {"name": name, "status": "error", "error": err}
    info = d["info"]
    ver = info["version"]
    files = d["releases"].get(ver, [])
    lic = info.get("license_expression") or [
        c for c in info.get("classifiers", []) if c.startswith("License")
    ] or (info.get("license") or "")[:120]
    tags = sorted({f["filename"].split("-")[-3] for f in files if f["filename"].endswith(".whl")})
    return {
        "name": name, "status": 200, "version": ver,
        "uploaded": min((f["upload_time"] for f in files), default=None),
        "license": lic, "requires_python": info.get("requires_python"),
        "wheel_python_tags": tags, "has_sdist_only": bool(files) and not tags,
    }


def main() -> None:
    out = {"accessed": time.strftime("%Y-%m-%d"), "source": "https://pypi.org/pypi/<name>/json",
           "packages": [fetch(n) for n in PACKAGES]}
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
