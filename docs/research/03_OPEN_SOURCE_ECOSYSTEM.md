# 03 — Open-Source Ecosystem

| Field | Value |
|---|---|
| Date | 2026-12-04 |
| Evidence | `evidence/pypi_snapshot_2026-12-04.json` (script `scripts/research/pypi_snapshot.py`; PyPI JSON API). Some packages timed out on the flaky network that day; they are marked "timeout" and their values below come from other sources named in the row |
| Licences | Detailed licence analysis (code vs weights vs data) is only in `08_MODEL_AND_LICENSE_REVIEW.md`; this file gives the declared package licence for orientation |
| Prior study | Branch `origin/cto-aii-001-foundation-docs` (2026-12-02, another machine) has a 4-document deep study and a wheel matrix; it was read, not re-copied. Where its claims were re-verified today, this file says so |

Columns: **Ver** = latest PyPI version (upload date); **Py** = `requires_python`; **Wheels** =
CPython tags of the latest release (`py3` = pure Python, `sdist` = source only).

## 1. Core image processing

| Package | Ver | Declared licence | Py | Wheels | Role (proposal) |
|---|---|---|---|---|---|
| numpy | 2.5.5 (2026-11-15) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | ≥3.12 | cp312–cp315 | core. Latest needs ≥3.12; MVP-A declares ≥3.11 with `numpy>=2.0` (older NumPy on 3.11) |
| opencv-python-headless | 4.10.0.84 pinned on mvp-a; PyPI latest: timeout today. Prior study (2026-12-02) recorded 5.1.0.95 (2026-11-17), consistent with `opencv-contrib-python-headless` 5.1.0.95 (2026-11-17) seen today | Apache-2.0 | ≥3.6 | cp37 abi3 | core (geometry, filters, ArUco). Floor ≥4.12.0 (CVE-2025-53644) |
| pillow | 13.0.0 (2026-10-16) | MIT-CMU | ≥3.11 | cp311–cp315 | core decoder (MVP-A D-004) |
| scipy | 1.18.1 (2026-08-21) | BSD | ≥3.12 | cp312–cp315 | not core; optional for texture/optimisation |
| scikit-image | 0.26.0 (2025-12-20) | BSD | ≥3.11 | cp311–cp314 | reference oracle in tests (GLCM, LBP, SSIM); not a runtime dep (proposal) |
| imageio | timeout | BSD-2 (prior study) | — | py3 | not needed |
| tifffile | 2026.11.26 (2026-11-27) | BSD-3-Clause | ≥3.12 | py3 | optional: scientific/multi-page TIFF |
| pyvips | 3.2.0 (2026-08-29) | MIT (wrapper); libvips LGPL | ≥3.7 | sdist (needs libvips) | optional for very large images (tiling, streaming); later wave |
| rawpy | 0.28.0 (2026-10-31) | MIT (LibRaw separately licensed) | ≥3.11 | cp311–cp315 | optional RAW decode; later wave |
| pillow-heif | timeout (prior: 1.9.0, BSD-3) | BSD-3; bundles libheif etc. | — | — | owner decision AII-OD-07 |
| defusedxml | 0.7.1 (2021-03-08) | PSF | — | py3 | only if XMP parsing is added |
| filetype / python-magic | 1.2.0 (2022) / 0.4.27 (2022) | MIT / MIT | — | py3 | not needed: MVP-A sniffs magic bytes itself |

## 2. Colour science

| Package | Ver | Declared licence | Py | Wheels | Role |
|---|---|---|---|---|---|
| colour-science | 0.4.7 (2025-12-06) | "OSI Approved" (BSD-3 in repo per prior study) | ≥3.11,<3.15 | py3 | **test oracle** for colour maths; optional `color` extra for spectral data, CCT, chromatic adaptation |
| opencolorio | 2.6.0 (2026-10-01) | copyright notice only in metadata (BSD-3 in repo per prior study [UNVERIFIED today]) | — | cp310–cp314 | out of scope (film/VFX colour management) |

## 3. Documents and PDF

| Package | Ver | Declared licence | Role |
|---|---|---|---|
| pypdfium2 | 5.15.2 (2026-11-09) | BSD-3-Clause, Apache-2.0 + dependency licences | proposed PDF page rasteriser (`pdf` extra) |
| pymupdf | 2.2 (2026-11-25) | **AGPL-3.0 or Artifex commercial** | excluded |
| pdf2image | timeout (needs poppler, GPL) | MIT wrapper | excluded by default |
| docling | 2.156.0 (2026-12-02) | MIT | consumer-side converter, not a dependency |

## 4. ML runtimes, detection, segmentation

| Package | Ver | Declared licence | Py | Wheels | Role |
|---|---|---|---|---|---|
| onnxruntime | 1.32.0 (2026-11-13) | MIT | ≥3.11 | cp311–cp314 (no cp315) | **default runtime** (`onnx` extra) |
| openvino | 2026.5.0 (2026-11-30) | Apache-2.0 | ≥3.11 | cp311–cp315 | optional runtime |
| onnx | 1.23.2 (2026-10-06) | Apache-2.0 | ≥3.10 | cp310–312, cp314 | model validation tooling (dev) |
| torch / torchvision | 2.15.0 / 0.29.2 (2026-10-28) | Apache-2.0+ / BSD | ≥3.11 | cp311–cp315 / py3 | **export only**, never a runtime dep |
| timm | 1.0.31 (2026-11-03) | Apache-2.0 | ≥3.10 | py3 | export source for backbones (weights per model) |
| transformers | 5.26.0 (2026-12-04) | Apache-2.0 | ≥3.11 | py3 | export source (DINOv2, SigLIP 2) |
| safetensors | 0.8.0 (2026-06-09) | Apache-2.0 | ≥3.10 | abi3 | weights format |
| ultralytics | 8.4.227 (2026-12-04) | **AGPL-3.0+** | ≥3.8 | py3 | excluded |
| rfdetr | 1.13.0 (2026-12-04) | Apache-2.0 (weights per size, see 08) | ≥3.10 | py3 | detection candidate via ONNX export |
| segment-anything / sam2 / sam3 | 1.0 (2023) / 1.1.0 (2024, sdist) / 0.1.4 (2026-05; PyPI says MIT but repo licence is the custom SAM License) | — | — | — | promptable segmentation candidates (SAM, SAM 2 only) |
| kornia | 0.9.2 (2026-11-16) | Apache-2.0 | ≥3.11 | py3 | not needed (PyTorch-based) |
| Detectron2, MMDetection, YOLOX | not on PyPI / stalled / stale | Apache-2.0 code | — | — | not proposed (maintenance; weights) |

## 5. OCR, similarity, datasets, augmentation, IQA

| Package | Ver | Declared licence | Py | Wheels | Role |
|---|---|---|---|---|---|
| paddleocr / paddlepaddle | 3.8.0 (2026-12-03) / 3.3.1 (2026-03-24) | Apache-2.0 | ≥3.9 / — | py3 / cp39–cp313 (no cp314) | model source; runtime via ONNX (paddle has no cp314 wheel) |
| tesserocr / pytesseract | 2.13.0 (2026-11-12) / 0.3.13 (2024-08-16) | MIT / Apache-2.0 | ≥3.10 / ≥3.8 | cp310–cp315 / py3 | Tesseract bindings (binary 5.5.5, 2026-11-26) |
| easyocr | 1.7.2 (2024-09-24) | Apache-2.0 | — | py3 | stale |
| python-doctr | 1.2.0 (2026-11-24) | Apache-2.0 | ≥3.11 | py3 | Latin documents; Arabic unproven |
| kraken | 7.3 (2026-12-04) | Apache-2.0 | ≥3.10,<3.15 | py3 | RTL research candidate |
| layoutparser | 0.3.4 (2022-04-06) | Apache-2.0 | ≥3.6 | py3 | stale (repo push 2024-08-15) |
| surya-ocr / marker-pdf | 0.24.0 / 2.2.1 | Apache-2.0 code; restricted weights | ≥3.10 | py3 | excluded by weights licence |
| olmocr | 0.4.27 (2026-03-12) | Apache-2.0 | ≥3.11 | py3 | VLM-based, GPU-oriented; research only |
| python-bidi / arabic-reshaper | 0.6.12 / 3.1.0 | **LGPL** / MIT | ≥3.10 | cp310–cp315 / py3 | display helpers for consumers; not in library output path (07 P-AR-1) |
| faiss-cpu | 1.16.0 (2026-11-10) | MIT | ≥3.10 | cp310–cp314 | ANN index candidate |
| hnswlib | 0.8.0 (2023-12-03) | none declared on PyPI | — | sdist only | stale; build risk |
| usearch | timeout | — | — | — | to check in W6 |
| imagehash | 4.3.2 (2025-02-01) | BSD-2 | — | py3 | perceptual hashes; small enough to re-implement (pHash/dHash are simple DCT/gradient hashes) |
| imagededup | 0.3.3.post2 (2025-08-15) | Apache-2.0 | ≥3.9 | cp39–cp312 (no cp313+) | reference only |
| fiftyone | timeout (prior: 1.22.1, Apache-2.0) | — | — | — | dataset UI; consumer tool, not a dependency |
| albumentations / albumentationsx | 2.0.8 (2025-05-27, archived) / 2.7.2 (2026-12-04) | MIT / **AGPL-3.0-only** | — | py3 | neither proposed; augmentation is out of scope for v1 |
| cleanvision / cleanlab | 0.3.7 / 2.9.0 | Apache-2.0 | — | py3 | reference designs for dataset audit (scenario E) |
| pyiqa | 0.1.17 (2026-11-28) | **PolyForm-Noncommercial-1.0.0** | ≥3.10 | py3 | research comparison only |
| piq | 0.8.0 (2023-07-04) | Apache-2.0 | — | py3 | stale; reference implementations of FR-IQA |
| supervision | 0.32.3 (2026-11-26) | MIT | ≥3.10 | py3 | annotation/visualisation; not needed |
| imgaug | 0.4.0 (2020-02-05) | MIT | — | py3 | unmaintained |

## 6. Research-only (medical) category

| Package | Ver | Declared licence | Note |
|---|---|---|---|
| monai | 1.6.2 (2026-11-18) | Apache-2.0 | PyTorch medical imaging framework |
| simpleitk | 2.5.8 (2026-11-19) | Apache-2.0 | registration/segmentation toolkit |
| pydicom | 3.0.2 (2026-03-19) | MIT | DICOM parsing |

**Proposal:** medical images are out of scope. DICOM may be refused by the allow-list with a
clear error. Any medical use needs regulatory work that this project does not plan.

## 7. Package name availability

PyPI JSON API on 2026-12-04: `aiimagekit` → **404 (not registered)**, `aidimagekit` (the
directive's typo) → 404, `aidatasetkit` → 404. A 404 means "no project with this name" on
that date. It is not a reservation, and PEP 541 name policies still apply. Publishing stays an owner decision (AII-OD-12).

## 8. Conclusions (engineering proposals)

1. Core stays **numpy + opencv-python-headless + pillow** (as on MVP-A). No other runtime
   dependency is justified for the classical waves.
2. **ONNX Runtime CPU** is the single default runtime for learned models. PyTorch is used only to
   export models offline.
3. Test oracles (scikit-image, colour-science, scipy) are **dev dependencies**, so independent
   implementations check our maths (AIDatasetKit independent-oracle lesson).
4. Python support: 3.11 is kept while MVP-A supports it, but the latest NumPy/SciPy/tifffile
   need ≥3.12. Proposal: support **3.12–3.14** from the first release and drop 3.11 (AII-OD-13).
   3.15 support is limited by colour-science (<3.15), kraken (<3.15) and onnxruntime (no cp315
   wheel).
