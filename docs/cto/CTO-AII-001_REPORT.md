# CTO-AII-001 Report: Research, Architecture and Master Plan

```text
PROJECT                       = AIImageKit — independent, general-purpose Python image library
DIRECTIVE                     = CTO-AII-001 (owner, written with ChatGPT); governance per AII-D-001,
                                scope per AII-D-002 (hybrid path)
LOCAL_PROJECT_PATH            = /home/mohammed/AIImageKit-research (git worktree of /home/mohammed/AIImageKit)
REPOSITORY_ROOT               = /home/mohammed/AIImageKit-research
GITHUB_REMOTE                 = https://github.com/mohammed0115/AIImageKit.git (public)
CURRENT_BRANCH                = research/cto-aii-001
INITIAL_COMMIT_SHA            = 6b0f824 ("first commit", README only = main)
REMOTE_PUSH_STATUS            = PUSHED: origin/research/cto-aii-001 (new branch, first pushed at 49a2710; this
                                status line added in the next commit). main, tags and PyPI untouched
PROJECT_ISOLATION_GATE        = PASS — only this worktree was written. The third-party
                                proof of concept, AIDatasetKit (/home/mohammed/AIDatasetKit-r1) and the mvp-a branch
                                (/home/mohammed/AIImageKit) were read only (file reads, git show/log/grep).
                                No third-party code or client data was copied. No AIDatasetKit code was copied.
```

## SCIENTIFIC_RESEARCH_STATUS

COMPLETE for the proposal stage. Documents `docs/research/01`–`08` are written. Every claim
carries a source or is labelled a proposal or [UNVERIFIED]. The bibliography (75 rows in
`01` §9) was machine-checked on 2026-12-04 against Crossref, DOI and arXiv. Four items could
not be confirmed and are marked NOT CONFIRMED: Zauner 2010, Burns 2000, IFN/ENIT 2002 and
the ISO 12233 edition. No claim relies on any of them alone. The network was unreliable during
the session, so some ecosystem facts are [UNVERIFIED] (AII-TD-07).

## RESEARCH_SOURCES

- PyPI JSON API snapshot of 70 packages: `docs/research/evidence/pypi_snapshot_2026-12-04.json`
  (script `scripts/research/pypi_snapshot.py`).
- Citation checks: `evidence/citations_crossref_2026-12-04.json` and
  `evidence/citations_ids_2026-12-04.json` (scripts `verify_citations.py`, `verify_ids.py`).
  A dblp attempt failed: `citations_dblp_2026-12-04.json` records only network errors and is
  kept for honesty.
- Hugging Face model API for weights licences (DINOv2, DINOv3, SigLIP 2, Nougat, Florence-2,
  SAM, SAM 3).
- GitHub README/LICENSE/MODEL_ZOO pages (Ultralytics licence page, Detectron2, SAM, RF-DETR,
  D-FINE, Surya, Tesseract tessdata_best, EasyOCR, docTR, Kraken, Albumentations).
- GitHub REST API (Tesseract release, Docling and LayoutParser repository state).
- NVD CVE-2025-53644, COCO/Open Images/PubLayNet/DocLayNet/DTD terms, and the Unicode UAX #9
  and #15, CIE 015:2018, IEC 61966-2-1, and JCGM 100:2008 pages.
- Read-only: the AIDatasetKit governance and remediation documents, the mvp-a branch, and the
  prior research branch `origin/cto-aii-001-foundation-docs`.

## PROPOSED_CAPABILITY_GROUPS

There are 19 groups: IO, QA (quality), GE (geometry), CO (colour), TX (texture), ME
(measurement), PR (privacy), HS (hashing), DS (dataset audit), CX (visual context), CORE,
MD (model infrastructure), OCR, DOC, DET, SEG, EMB, SIM and OPS.

## PROPOSED_ATOMIC_CAPABILITIES

There are **95** (`docs/cto/CAPABILITY_MATRIX.csv`). This is a **proposed denominator, not a
final one**:

- 26 are in progress on `mvp-a`. That branch reports code plus synthetic tests at `18c665e`;
  the work is unmerged and has not been independently reviewed.
- 69 are proposed.
- 0 are certified.

## PROPOSED_MVP_SCOPE

MVP-A is unchanged (AII-D-002): IO-01…06, QA-01…05, GE-01…05, CO-01…06 and CX-01…03.

Before certification it needs:

1. the OpenCV security floor (AII-DEF-001);
2. an independent review;
3. a first local real-photo run;
4. the register merge.

Texture (an MVP-A scope item, not started) is proposed for W2 as TX-01 and TX-02.

## PROPOSED_ARCHITECTURE

The architecture is described in `docs/architecture/SYSTEM_ARCHITECTURE.md` and its
companion documents. Its main points:

- **Layers.** L0 core → L1 io → L2 classical → L3 optional learned → L4 composition → L5
  CLI/interop. An AST test enforces the layering.
- **Results.** Frozen dataclass results carry Measurement/Verdict evidence. Error codes and
  limit fields are uniform. Schemas are versioned independently of the package.
- **Learned models.** These use an ONNX Runtime CPU adapter registry with SHA-256 and licence
  gates and no downloads.
- **Security.** Hostile-input limits are set for bytes, pixels, frames, working memory,
  deadlines, batch, model size, temp storage, OCR text and context size.

## PROPOSED_DEPENDENCIES

| Use | Dependencies |
|---|---|
| Core | numpy, opencv-python-headless (≥4.12.0), pillow |
| Extras | `onnx` (onnxruntime), `ocr` (+ Tesseract binding), `similarity` (faiss-cpu), `pdf` (pypdfium2), `color` (colour-science), `openvino` (optional) |
| Development and test oracles | pytest, hypothesis, ruff, mypy, scikit-image, colour-science, scipy |

PyPI names `aiimagekit` and `aidimagekit` were both unregistered (404) on 2026-12-04.

## LICENSE_RISKS

Top risks, all verified 2026-12-04 (`docs/research/08`):

| Item | Licence | Scope |
|---|---|---|
| Ultralytics | **AGPL-3.0** | code **and** trained models |
| AlbumentationsX | **AGPL-3.0** (the original MIT package is archived) | code |
| PyMuPDF | **AGPL** | code |
| pyiqa | **PolyForm-Noncommercial** | code |
| Nougat | **CC-BY-NC-4.0** | weights |
| Detectron2 model zoo | **CC-BY-SA 3.0** | weights |
| torchvision SWAG; timm FB WSL/SSL | CC-BY-NC | weights |
| SAM 3 | custom **SAM License** (gated; the PyPI "MIT" label is wrong) | code and weights |
| DINOv3 | custom licence, gated | weights |
| Surya | revenue-capped OpenRAIL-M (USD 5M) | weights |
| RF-DETR `plus` sizes | PML 1.0 | weights |

Other licence points:

- Weights inherit the terms of their training data (ImageNet is non-commercial).
- **Clean options:** OpenCV, Pillow, ONNX Runtime (MIT), OpenVINO, SAM and SAM 2,
  DINOv2, SigLIP 2, PaddleOCR PP-OCRv5, Tesseract `ara`, RF-DETR N/S/M/L, and faiss-cpu.
- **Patents:** HEIC carries HEVC patent questions.
- **Unverified:** the OpenAI CLIP model-card terms could not be re-read today.

## SUPPORTED_IMAGE_TYPES_PROPOSAL

**Core:** JPEG, PNG, WebP, TIFF and BMP (the MVP-A allow-list), up to 50 MP by default, with
the first frame or a bounded number of frames.

**Extras:** RAW (rawpy), PDF pages (pypdfium2) and very large images (pyvips). HEIC/AVIF only
by owner decision (AII-OD-07).

**Refused:** SVG, PSD, ICO, GIF animations (beyond the first frame), DICOM (medical is out of
scope) and anything not on the allow-list.

## SUPPORTED_MODEL_TASKS_PROPOSAL

The following tasks are gated behind W4 model infrastructure:

| Task | Candidate models |
|---|---|
| OCR | detection and recognition (Tesseract; PP-OCRv5 via ONNX) |
| Embeddings | image (DINOv2); image–text (SigLIP 2) |
| Detection | RF-DETR Apache sizes / RT-DETR-family COCO checkpoints |
| Promptable segmentation | SAM / SAM 2 |
| Layout | later |
| NR-IQA | research only |

## CPU_EXECUTION_STRATEGY

- Everything runs on CPU by default.
- Classical code uses NumPy/OpenCV, with no implicit thread pools.
- Learned models use the ONNX Runtime CPU execution provider (EP).
- Batch work runs in process workers, isolated from native crashes.
- Cooperative deadlines apply throughout.

## GPU_EXECUTION_STRATEGY

- GPU is optional and explicit: `Runtime(providers=[CUDA | DirectML | CoreML | OpenVINO])`.
- It is never required by a test.
- Every GPU path has CPU reference outputs and a parity tolerance.
- PyTorch is used only offline, to export models.

## SECURITY_STRATEGY

The details are in `docs/architecture/SECURITY_AND_RESOURCE_MODEL.md`:

- Decompression-bomb and format-confusion guards (exist on mvp-a).
- Frame and working-memory limits.
- No pickle, no `trust_remote_code`, no ONNX custom ops; SHA-256-verified models.
- EXIF/GPS are reported, not returned, and stripped on save. Redaction uses solid fill.
- OCR text is tagged untrusted, with bidi and control characters stripped and its length capped.
- Dependency security floors, the first being OpenCV ≥4.12.0 (CVE-2025-53644).

## TESTING_STRATEGY

The full plan is in `docs/cto/TEST_STRATEGY.md`:

- **Test kinds:** unit, independent-oracle, property-based, fuzz, security, architecture,
  contract and scenario tests, plus local real-data tests.
- **Quality bar:** `-W error`, `mypy --strict` from the first commit, with no baselines.
- **CI matrix:** 3 OS × Python 3.12–3.14 × minimum and latest dependencies, plus no-extras
  and extras jobs.

## BENCHMARK_STRATEGY

The full plan is in `docs/cto/BENCHMARK_STRATEGY.md`:

- **Inputs:** 720p, 1080p, 4K, 12 MP and 24 MP; batches of 1, 10, 100 and 1000.
- **Measurements:** cold and warm (≥3 repetitions, median and p95), peak RSS, and the full
  environment record, written as JSON evidence per SHA.
- **Rules:** runs are serial only, and no numbers are claimed before they are measured.

## AIDATASETKIT_LESSONS_APPLIED

1. Decisions, status and capability matrices are kept as data, with a single source of truth
   (AII-D-005).
2. Strict mypy and broad ruff from day one, with no baseline (lesson from AIDatasetKit's 112-error baseline).
3. The error-code registry and uniform limit field names come first (lessons from R3-B).
4. A layering test with forbidden imports, and an offline/no-pickle scan.
5. Cooperative deadlines.
6. A schema-shape version guard.
7. One schema source.
8. Independent oracles and independent review before certification. A reviewer from a different model family than the implementer is
   required.
9. Licences are verified at the source, and synthetic results are never presented as real.
10. Platform claims are made only from CI on the exact SHA. Benchmarks are serial and record RSS.
11. Separate worktrees and frozen file ownership for parallel streams.
12. Every defect gets a regression test.

## AIDATASETKIT_INTEGRATION_PROPOSAL

The details are in `docs/architecture/AIDATASETKIT_INTEGRATION.md`:

- The integration is a data contract, not an import. AIImageKit exports image-record tables
  (CSV/JSONL, plus Parquet if pyarrow is present) with a schema sidecar, and AIDatasetKit loads
  them unmodified.
- There is no circular dependency. An optional third-party bridge package is possible later.
- Vocabularies are aligned: section status, truth kind, readiness ladder and limit fields.

## CONSUMER_INTEGRATION

The details are in `docs/architecture/CONSUMER_INTEGRATION.md`:

- A downstream application is a consumer only. It pins a SHA and calls the generic APIs.
- Capture flow, product logic, user-facing messages and per-use-case thresholds stay in the
  consumer.
- On provenance, a spot check found no copied code. A full clean-room review and the decision
  on client-derived default thresholds are open (AII-R-03, AII-OD-06).

## IMPLEMENTATION_WAVES

| Wave | Scope |
|---|---|
| MVP-A | in progress |
| W0 | research approval |
| W1 | hardening and foundations |
| W2 | classical extension: texture, calibration, measurement, colour |
| W3 | datasets, privacy, hashing, I/O extras |
| W4 | model infrastructure |
| W5 | Arabic and English OCR, PDF pages |
| W6 | embeddings and visual search |
| W7 | detection and segmentation |
| W8 | advanced work |

Only MVP-A is authorised.

## CRITICAL_PATH

MVP-A merge → W1 → W4 → W5 (OCR on the owned Arabic gold set).

The long-lead items are outside the code and should start at W0:

- the Arabic gold set (AII-OD-10);
- the colour chart reference data (AII-OD-14; decided 2026-12-05, OD-B: no chart, chart-free calibration next);
- the real-photo labels (AII-OD-15).

## PARALLEL_WORKSTREAMS

After W1, three streams can run in separate worktrees with frozen file ownership:

| Stream | Scope |
|---|---|
| S1 | classical extension (W2) |
| S2 | datasets, privacy and hashing (W3) |
| S3 | model infrastructure (W4) |

A fourth stream, S4, covers gold sets and evaluation and is led by the owner. Shared files
belong only to the integration owner.

## OPEN_RISKS

The full register is in `docs/cto/RISK_REGISTER.md` (15 risks). The top ones:

- licence contamination or drift;
- unknown Arabic OCR accuracy and bidi corruption;
- prompt injection through OCR;
- decoder CVEs;
- synthetic-only thresholds;
- non-independent acceptance;
- the shared, RAM-tight machine and flaky network;
- a public repository with an undecided licence.

## OPEN_ARCHITECTURAL_DECISIONS

These are AII-OD-01…15 in `docs/cto/DECISION_LOG.md`. The key ones:

- the project licence (OD-01);
- approval of the wave order (OD-02);
- a legal review for models (OD-03);
- merging the mvp-a registers (OD-04);
- client-derived default thresholds (OD-06);
- HEIC (OD-07);
- Tesseract binary (OD-08);
- PDF scope (OD-09);
- the Arabic gold set (OD-10);
- dropping Python 3.11 (OD-13);
- the colour chart and reference data (OD-14; decided, OD-B);
- the real-photo programme (OD-15).

Proposed CTO decisions awaiting the owner: AII-D-004, 006–010, 012 and 013.

## FILES_CREATED

| Area | Files |
|---|---|
| Root | `AGENTS.md` |
| `docs/research/` | `01_SCIENTIFIC_FOUNDATIONS.md`, `02_ALGORITHM_CATALOG.md`, `03_OPEN_SOURCE_ECOSYSTEM.md`, `04_COMPETITIVE_ANALYSIS.md`, `05_DATASETS_AND_EVALUATION.md`, `06_COLOR_TEXTURE_AND_CALIBRATION.md`, `07_ARABIC_OCR_AND_DOCUMENTS.md`, `08_MODEL_AND_LICENSE_REVIEW.md` |
| `docs/research/evidence/` | `pypi_snapshot_2026-12-04.json`, `citations_crossref_2026-12-04.json`, `citations_ids_2026-12-04.json`, `citations_dblp_2026-12-04.json` |
| `scripts/research/` | `pypi_snapshot.py`, `verify_citations.py`, `verify_ids.py` |
| `docs/architecture/` | `SYSTEM_ARCHITECTURE.md`, `CORE_IMAGE_CONTRACT.md`, `PUBLIC_API_DESIGN.md`, `MODEL_ADAPTER_ARCHITECTURE.md`, `SECURITY_AND_RESOURCE_MODEL.md`, `AIDATASETKIT_INTEGRATION.md`, `CONSUMER_INTEGRATION.md` |
| `docs/cto/` | `MASTER_IMPLEMENTATION_PLAN.md`, `MASTER_EXECUTION_STATUS.md`, `MASTER_DEPENDENCY_GRAPH.md`, `CAPABILITY_MATRIX.csv`, `SCENARIO_CATALOG.md`, `ACCEPTANCE_CRITERIA.md`, `DEFECT_REGISTER.md`, `RISK_REGISTER.md`, `TECHNICAL_DEBT_REGISTER.md`, `DECISION_LOG.md`, `TEST_STRATEGY.md`, `BENCHMARK_STRATEGY.md`, `RELEASE_STRATEGY.md`, `CTO-AII-001_REPORT.md` |

## Status and approval

```text
UNAUTHORIZED_CHANGES          = 0
RUNTIME_IMPLEMENTATION_STARTED = YES on branch mvp-a by owner decision AII-D-002, classical MVP-A only; NO on this branch
CTO_DECISION_REQUIRED         = YES — approve the research and architecture (W0), the proposed
                                decisions AII-D-004/006–010/012/013, and answer AII-OD-01…15
                                (owner: licence, legal review, gold sets, chart data, HEIC, PyPI);
                                obtain the ChatGPT independent review of this branch
FINAL_GATE                    = AWAITING_CTO_ARCHITECTURE_APPROVAL
```

## Push

`git push -u origin research/cto-aii-001` succeeded on 2026-12-04 and created a new remote
branch. Only this branch was pushed. No force-push, no tags, no change to `main`, no PyPI.
