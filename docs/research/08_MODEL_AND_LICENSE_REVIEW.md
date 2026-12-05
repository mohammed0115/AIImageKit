# 08 — Model and Licence Review (code, weights, datasets)

| Field | Value |
|---|---|
| Directive | CTO-AII-001 (research before implementation; licences of code **and** weights **and** datasets) |
| Date | 2026-12-04. Every row was checked on this date unless marked otherwise |
| Status | RESEARCH. Every adoption is an **Engineering proposal** awaiting owner/CTO approval |
| Not legal advice | These are engineering readings of public licence texts. Before shipping a commercial product with any learned model, the owner should get a legal review (open decision AII-OD-03) |

Package versions and declared licences come from the reproducible PyPI snapshot
(`docs/research/evidence/pypi_snapshot_2026-12-04.json`, script
`scripts/research/pypi_snapshot.py`). Weights licences come from Hugging Face model API tags
(`https://huggingface.co/api/models/<id>`), repository README/LICENSE/MODEL_ZOO files, and vendor
licence pages. For the ecosystem view (maintenance, wheels, runtime fit), see
`03_OPEN_SOURCE_ECOSYSTEM.md`. This document covers only licensing, and it is the single
licence source for the project.

## 1. Why three licence layers

**Scientific/legal fact.** A learned capability has three separately licensed artefacts:

1. **Code** (library, training and inference code).
2. **Weights** (the trained parameters). These are often licensed differently from the code.
3. **Training data**. Its terms can restrict the weights. For example, timm states that you
   should assume the original dataset licence applies to the weights.

A permissive code licence (MIT/Apache) says nothing about the weights. A permissive weights tag
on a hub does not settle dataset-derived restrictions.

**Engineering proposal (P-LIC-1).** Every model the library can load must be registered with
four licence fields: `code_licence`, `weights_licence`, `training_data_note` and
`commercial_use` (`allowed` / `restricted` / `forbidden` / `unknown`). A model whose
`commercial_use` is not `allowed` can only be loaded with an explicit
`accept_licence=<spdx-or-id>` argument. Such a model is never part of a default extra. The
registry design is in `docs/architecture/MODEL_ADAPTER_ARCHITECTURE.md`.

## 2. Licence classes and the project policy (proposal P-LIC-2)

| Class | Examples (verified below) | Core / default extras | Optional opt-in extra | Notes |
|---|---|---|---|---|
| Permissive (MIT, BSD, Apache-2.0, HPND/MIT-CMU) | OpenCV, NumPy, Pillow, ONNX Runtime, OpenVINO, SAM, SAM 2, DINOv2, SigLIP 2, PaddleOCR, Tesseract `ara` traineddata | yes | yes | Keep NOTICE/attribution |
| Weak copyleft (LGPL, MPL) | libvips/pyvips (LGPL), python-bidi (LGPL, declared on PyPI 2026-12-02 snapshot; re-checked in evidence JSON) | no | yes, dynamic linking only | LGPL is fine when used as a separately installed shared library. Avoid static vendoring |
| Strong copyleft (GPL, AGPL) | Ultralytics (AGPL-3.0, code **and** trained models), AlbumentationsX (AGPL-3.0 or commercial), PyMuPDF (AGPL or commercial), poppler (GPL) used via pdf2image | **never** | only by recorded owner decision, as a separately installed plug-in | AGPL network clause: a service that uses it must offer its full source |
| Share-alike weights | Detectron2 model zoo (CC-BY-SA 3.0) | never | opt-in only | Share-alike can attach to derivative models |
| Non-commercial weights or data | Nougat weights (CC-BY-NC-4.0), torchvision SWAG weights and timm FB WSL/SSL/SWSL weights (CC-BY-NC-4.0), ImageNet-trained classifiers (data terms: non-commercial research) | never | research mode only (`commercial_use=forbidden`) | Most of the public IQA and Arabic OCR datasets are in this class (see `05_DATASETS_AND_EVALUATION.md`) |
| Custom or field-of-use licences | SAM 3 ("SAM License", gated), DINOv3 ("dinov3-license", gated manual), Surya weights (modified AI Pubs OpenRAIL-M: free under USD 5M funding/revenue), RF-DETR `plus` sizes (Roboflow PML 1.0), OpenAI CLIP (MIT code; model card restricts deployment, see §4) | never | opt-in with `accept_licence`, owner decision per model | These are not OSI licences. Revenue thresholds and use bans can change |

## 3. Verified licence table: detection, segmentation, runtimes

Source: verification by a research agent on 2026-12-04, using PyPI JSON, GitHub REST
(repo licence), README/LICENSE/MODEL_ZOO files, HF model API and ultralytics.com/license.

| Item | Version (date) | Code licence | Weights licence | Commercial reading |
|---|---|---|---|---|
| PyTorch `torch` | 2.15.0 (2026-10-28) | Apache-2.0 + bundled BSD/MIT/BSL/ISC/Zlib | n/a | allowed. Needed only to export models, not at runtime (proposal) |
| `torchvision` | 0.29.2 (2026-10-28) | BSD-3-Clause | README: weights "may have their own licenses"; SWAG = CC-BY-NC-4.0; ImageNet-trained ones inherit ImageNet terms | code allowed. Weights decided per model |
| `timm` | 1.0.31 (2026-11-03) | Apache-2.0 | varies per model. README: "assume the original dataset license applies" | code allowed. Weights decided per model |
| `onnxruntime` | 1.32.0 (2026-11-13) | MIT | n/a | allowed. **Proposed CPU runtime** |
| `openvino` | 2026.5.0 (2026-11-30) | Apache-2.0 | n/a | allowed. Alternative CPU runtime (Intel) |
| `onnx` | 1.23.2 (2026-10-06) | Apache-2.0 | ONNX Model Zoo deprecated ("historical purposes only"); weights inherit source licence | do not depend on the zoo |
| `ultralytics` | 8.4.227 (2026-12-04) | **AGPL-3.0** or paid Enterprise | **AGPL-3.0**. ultralytics.com/license: trained models also fall under AGPL-3.0 | **forbidden by default** |
| YOLOX | 0.3.0 (2022-04-22) | Apache-2.0 | [UNVERIFIED] no separate statement | permissive but unmaintained |
| RT-DETR / RT-DETRv2 | source only | Apache-2.0 | [UNVERIFIED]; Objects365-pretrained variants carry dataset caveats | allowed for COCO-only checkpoints after verification |
| RF-DETR `rfdetr` | 1.13.0 (2026-12-04) | Apache-2.0 | Apache-2.0 for detection N/S/M/L, all Seg, Keypoint; **PML 1.0** for Atto/Femto/Pico/XL/2XL (`rfdetr[plus]`) | allowed for the Apache sizes only. Never `rfdetr[plus]` |
| D-FINE | source only | Apache-2.0 | README: Objects365 checkpoints "should not be assumed to be commercially cleared" | COCO-only checkpoints only |
| Detectron2 | v0.6 (2021-11), not on PyPI | Apache-2.0 | **CC-BY-SA 3.0** (MODEL_ZOO.md) | share-alike. Avoid |
| MMDetection | 3.3.0 (2024-01-05) | Apache-2.0 | varies [UNVERIFIED] | stalled. Avoid |
| Segment Anything (SAM) | 1.0 (2023-04-06) | Apache-2.0 | Apache-2.0 (README; HF `facebook/sam-vit-base` apache-2.0). SA-1B dataset itself is research-licensed (applies to the data, not the weights) | allowed |
| SAM 2 / 2.1 | `sam2` 1.1.0 (2024-12-21, sdist only) | Apache-2.0 (demo fonts OFL-1.1) | Apache-2.0 (HF `sam2.1-hiera-large`) | allowed |
| SAM 3 | `sam3` 0.1.4 (2026-05-26) | custom **SAM License** (GitHub NOASSERTION; the PyPI "MIT" classifier is wrong) | same, **gated** (manual approval) | custom terms (use bans, patent termination). Opt-in only |
| MobileSAM | source only | Apache-2.0 | [UNVERIFIED] | probably allowed. Verify before use |
| EfficientSAM | 1.0.0 (2025-10-13) | Apache-2.0 | [UNVERIFIED] | probably allowed. Verify before use |
| Grounding DINO | 0.1.0-alpha2 (2023-04) | Apache-2.0 | Apache-2.0 (HF `IDEA-Research/grounding-dino-base`) | allowed, via the transformers port |
| Florence-2 | HF card 2025-08-04 | remote code | **MIT** (`microsoft/Florence-2-base/-large`) | weights allowed. Needs `trust_remote_code`, which is forbidden by the security model unless the code is vendored and reviewed |
| `transformers` | 5.26.0 (2026-12-04) | Apache-2.0 | per model card | allowed. `trust_remote_code=True` forbidden |
| `safetensors` | 0.8.0 (2026-06-09) | Apache-2.0 | n/a | allowed. **Mandatory weights format** (proposal) |

## 4. Verified licence table: embeddings, similarity, data tools

| Item | Code licence | Weights licence (HF API, 2026-12-04) | Commercial reading |
|---|---|---|---|
| DINOv2 (`facebook/dinov2-base`) | Apache-2.0 | **apache-2.0**, not gated | allowed. **Proposed default image-embedding model** |
| DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`) | — | **other ("dinov3-license")**, gated: manual | custom terms. Opt-in only |
| SigLIP 2 (`google/siglip2-base-patch16-224`) | Apache-2.0 (transformers) | **apache-2.0**, not gated | allowed. **Proposed text-image embedding model** |
| OpenAI CLIP | MIT (github.com/openai/CLIP) | MIT repo. The model card's out-of-scope section (fetch failed with ECONNRESET today; not re-quoted here) restricts deployed use | [UNVERIFIED today] Treat as `restricted` until the model card is re-read |
| open_clip | MIT (PyPI) | per checkpoint; LAION-trained checkpoints inherit dataset caveats | decide per checkpoint |
| Albumentations (original) | MIT, **archived 2025-07-10**, "no longer actively maintained" | n/a | allowed but frozen |
| AlbumentationsX | **AGPL-3.0 or commercial** ("not compatible with MIT, Apache, BSD") | n/a | **forbidden by default** |
| pyiqa (IQA-PyTorch) 0.1.17 | **PolyForm-Noncommercial-1.0.0** (PyPI `license_expression`, 2026-12-04) | per metric | **forbidden** in commercial use; research comparison only |
| FAISS, hnswlib, ImageHash, imagededup, FiftyOne, cleanlab, cleanvision, piq, Kornia, supervision | see `03_OPEN_SOURCE_ECOSYSTEM.md` §5 (PyPI declared licences) | n/a or per model | permissive per PyPI declarations; hnswlib declares none on PyPI (repo LICENSE to be checked) |

## 5. Verified licence table: OCR and documents

| Item | Version (date) | Code licence | Model/traineddata licence | Commercial reading |
|---|---|---|---|---|
| PaddleOCR | 3.8.0 (2026-12-03) | Apache-2.0 | PP-OCRv5 models Apache-2.0 (PaddleOCR repo; the Arabic mobile recognition model is listed Apache-2.0 by a secondary catalogue [secondary source]) | allowed. **Proposed primary Arabic OCR candidate**, run through ONNX Runtime |
| `paddlepaddle` | 3.3.1 (2026-03-24) | Apache-2.0 | n/a | allowed, but heavy. Avoid at runtime by using the ONNX exports (proposal) |
| Tesseract | 5.5.5 (2026-11-26, GitHub release) | Apache-2.0 | `tessdata_best` incl. `ara.traineddata`: "All data in the repository are licensed under the Apache-2.0 License" | allowed. **Proposed baseline OCR** (CPU, mature) |
| EasyOCR | 1.7.2 (2024-09-24) | Apache-2.0 | weights licence not stated on the repo page [UNVERIFIED] | code allowed. Weights unknown. Maintenance stale |
| docTR | 1.2.0 | Apache-2.0 | Arabic support not stated on the repo page [UNVERIFIED] | allowed. Arabic unproven |
| Kraken | — | Apache-2.0 | Zenodo model repository; per-model licences not stated on the README [UNVERIFIED] | code allowed. RTL/BiDi support stated |
| LayoutParser | last push 2024-08-15 | Apache-2.0 | per model | allowed but stale |
| Docling (IBM) | active (push 2026-12-04) | MIT | uses third-party OCR engines with their own licences | allowed. Candidate for document conversion (later wave) |
| Surya OCR | 0.24.0 (2026-11-13) | Apache-2.0 (PyPI and README) | **modified AI Pubs OpenRAIL-M**: "free for research, personal use, and startups under $5M funding/revenue" | **restricted**. Not in defaults. Its README also reports 45.4 % on its own Arabic benchmark row (vendor figure) |
| Marker | 2.2.1 (2026-11-27) | Apache-2.0 (PyPI) | uses Surya weights (above) | restricted through its weights |
| Nougat | — | MIT (code) | **cc-by-nc-4.0** (`facebook/nougat-base`) | forbidden in commercial use |
| QARI-OCR (Arabic VLM, NAMAA-Space) | HF | fine-tune of Qwen2-VL-2B-Instruct | HF tag apache-2.0 on v0.1; v0.2.2.1 licence field not confirmed; base-model terms apply [UNVERIFIED] | research-only until confirmed. A 2B VLM is also too heavy for a CPU-first default |
| `arabic-reshaper` | 3.1.0 (2026-11-02) | MIT | n/a | allowed (display only; see `07_ARABIC_OCR_AND_DOCUMENTS.md`) |

## 6. Image I/O and colour licences (summary)

The full table is in `03_OPEN_SOURCE_ECOSYSTEM.md` §2. The licence-critical points:

- **OpenCV** is Apache-2.0 since 4.5.0. SIFT is in the main module because its patent expired
  in 2020 [verification row in 03].
- **Pillow** (MIT-CMU) is permissive.
- **pillow-heif** is BSD-3-Clause, but its wheels bundle libheif (LGPL) and HEVC decoders.
  HEVC has **patent-pool** implications separate from copyright. HEIC support is therefore an
  owner decision (AII-OD-07), which MVP-A also asks (MVP_A_REPORT §4 Q5).
- **PyMuPDF** is AGPL or commercial. **pdf2image** needs poppler (GPL). For PDF rasterisation
  the permissive candidate is **pypdfium2** (Apache-2.0 / BSD-3 per PyPI; see 03).
- **pyvips** (MIT wrapper) needs **libvips** (LGPL-2.1+).

## 7. Dataset licences

These are covered in `05_DATASETS_AND_EVALUATION.md` §3, because they decide what the library
may be *evaluated* on. Datasets are never bundled or redistributed.

## 8. Rules proposed for the decision log

| ID | Proposal |
|---|---|
| P-LIC-1 | Four licence fields per registered model; non-`allowed` models need `accept_licence` |
| P-LIC-2 | The class policy in §2: no GPL/AGPL, share-alike or non-commercial items in core or default extras |
| P-LIC-3 | Weights only in `safetensors` or ONNX. Never pickle. `torch>=2.6` if torch is ever used at runtime (`weights_only=True` became the default in 2.6.0) |
| P-LIC-4 | No hub downloads by the library. The operator fetches weights; the library verifies SHA-256 |
| P-LIC-5 | A licence review is part of every model-gate exit (`docs/cto/ACCEPTANCE_CRITERIA.md` AC-MODEL-*) |
| P-LIC-6 | The project's own licence is an owner decision (AII-OD-01). MVP-A's `pyproject.toml` says "Proprietary (owner decision pending)", but the GitHub repository is public |

## 9. Sources (accessed 2026-12-04)

- PyPI JSON API, `https://pypi.org/pypi/<name>/json`. Snapshot in `evidence/pypi_snapshot_2026-12-04.json`.
- https://ultralytics.com/license
- https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md
- https://github.com/facebookresearch/segment-anything ; https://github.com/facebookresearch/sam2 ; https://github.com/facebookresearch/sam3
- https://github.com/roboflow/rf-detr ; https://github.com/Peterande/D-FINE ; https://github.com/lyuwenyu/RT-DETR
- https://github.com/pytorch/vision (README, weights note) ; https://github.com/huggingface/pytorch-image-models (README)
- PyTorch 2.6.0 release notes (torch.load `weights_only` default)
- https://github.com/onnx/models (deprecation notice)
- https://huggingface.co/api/models/facebook/dinov2-base ; .../facebook/dinov3-vitb16-pretrain-lvd1689m ; .../google/siglip2-base-patch16-224 ; .../facebook/nougat-base ; .../microsoft/Florence-2-base ; .../facebook/sam3
- https://github.com/openai/CLIP (licence) ; model card fetch failed (network), item kept [UNVERIFIED]
- https://github.com/albumentations-team/albumentations (archived notice)
- https://github.com/datalab-to/surya (licence section)
- https://github.com/tesseract-ocr/tessdata_best ; https://api.github.com/repos/tesseract-ocr/tesseract/releases/latest
- https://github.com/JaidedAI/EasyOCR ; https://github.com/mindee/doctr ; https://github.com/mittagessen/kraken
- https://api.github.com/repos/docling-project/docling ; https://api.github.com/repos/Layout-Parser/layout-parser
- https://huggingface.co/NAMAA-Space/Qari-OCR-0.1-VL-2B-Instruct ; arXiv 2506.02295 (QARI-OCR paper)
