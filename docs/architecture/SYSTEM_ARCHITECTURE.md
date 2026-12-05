# System Architecture

| Field | Value |
|---|---|
| Status | **PROPOSED — NOT IMPLEMENTED** beyond MVP-A. The MVP-A packages exist on branch `mvp-a` (read at `18c665e`; unmerged, not independently reviewed) |
| Owner of this document | CTO (AI agent), AII-D-001. Reviewer: ChatGPT (independent advisor). Approval: owner |
| Related | `CORE_IMAGE_CONTRACT.md` (types and results), `PUBLIC_API_DESIGN.md` (API surface), `MODEL_ADAPTER_ARCHITECTURE.md` (ML), `SECURITY_AND_RESOURCE_MODEL.md` (limits), `AIDATASETKIT_INTEGRATION.md`, `CONSUMER_INTEGRATION.md` |

## 1. Goals and non-goals

**Goals**

1. A general-purpose Python library for images: loading, quality, geometry, colour, texture,
   measurement, OCR, detection, segmentation, similarity, dataset quality, privacy, and
   structured visual context for AI agents.
2. A deterministic, CPU-first classical core with few dependencies (NumPy, OpenCV headless,
   Pillow) that is useful on its own.
3. Learned capabilities are optional extras. They are loaded lazily, run offline through
   ONNX Runtime by default, and use only explicitly installed, checksum-verified,
   licence-recorded weights.
4. Every result is machine-readable, versioned, and carries its evidence (value, limit,
   verdict), confidence, provenance and limitations.
5. Hostile input is assumed everywhere. Every resource is bounded.

**Non-goals**

- No consumer business logic (sessions, products, capture flows).
- No cloud APIs, LLM calls, telemetry or automatic downloads inside the library.
- No training framework. Training and fine-tuning happen outside the library. The library
  consumes exported weights.
- No video pipeline in v1. Multi-frame inputs are limited to "first frame" or bounded frame
  iteration (proposal).
- No medical/diagnostic use. MONAI/SimpleITK are listed as research-only references.

## 2. Layered package structure

Layers may import only downward. An AST-based architecture test (the AIDatasetKit lesson,
`03` and `docs/cto/TEST_STRATEGY.md` §4) enforces this from the first merged commit.

| Layer | Package(s) | Responsibility | Status |
|---|---|---|---|
| L0 core | `aiimagekit.core` | exceptions and error codes, limits, deadlines, shared types (`Measurement`, `Verdict`), provenance, canonical serialisation, logging (`NullHandler`) | exists on mvp-a (exceptions, limits, types); error codes, deadlines, provenance: proposed |
| L1 io | `aiimagekit.io` | sniffing, safe decode, metadata (EXIF/ICC/GPS) report and stripping, safe encode/write, optional decoders (HEIF, RAW, PDF pages) as extras | `load_image` exists on mvp-a; metadata privacy, writer and extras: proposed |
| L2 classical analysis | `quality`, `geometry`, `color`, `texture`, `profile`, `enhance`, `measure`, `hashing`, `privacy` | deterministic algorithms with no learned weights | quality/geometry/color exist on mvp-a; the rest proposed |
| L3 learned (optional) | `aiimagekit.models` (registry, adapters, runtimes), `ocr`, `detect`, `segment`, `embed`, `document` | model-backed capabilities behind the adapter contract | proposed; **not authorised** (AII-D-002) |
| L4 composition | `context` (VisualContext), `analyze` (facade), `similarity` (index), `datasets` (image-dataset audit), `evaluate` (gold-set harness) | assembly from L0–L3 results; no new pixel maths | context/analyze/evaluate exist on mvp-a; similarity/datasets proposed |
| L5 edges | `aiimagekit.cli`, `aiimagekit.interop` (record export for AIDatasetKit and others) | thin wrappers | proposed |

Rules (proposal R-ARCH):

1. L0 imports only the standard library and NumPy.
2. L2 never imports L3. A classical function never triggers a model load.
3. L3 modules import their heavy dependency (onnxruntime, tesserocr…) **inside** adapter
   factories, never at module import. `import aiimagekit` must succeed with only the core
   dependencies installed, and a test runs without any extra installed.
4. L4 does not recompute. It assembles results that L2/L3 already produced (AIDatasetKit
   lesson: "assembly never recomputes").
5. No layer imports `aidatasetkit`, consumer code, network libraries, `pickle`, or `yaml.load`.
   An offline/hygiene test (it exists on mvp-a as `test_package_hygiene`) enforces this.

## 3. Data flow

```
 bytes/path/stream ──► io.load_image(limits) ──► LoadedImage (uint8 BGR + load record)
                                                   │
          ┌───────────────┬───────────────┬────────┴──────┬───────────────┬──────────────┐
          ▼               ▼               ▼               ▼               ▼              ▼
     quality.*       geometry.*        color.*        texture.*       models/ocr/…    hashing.*
     (Measurement,   (homography,     (Lab, ΔE00,     (proposed)      (proposed,      (proposed)
      Verdict)        pose, rectify)   calibration)                    opt-in)
          └───────────────┴───────────────┴───────┬───────┴───────────────┴──────────────┘
                                                  ▼
                                   context.VisualContext (schema-versioned JSON)
                                                  ▼
                              consumer (app, AI agent, AIDatasetKit via interop records)
```

## 4. Internal image representation

- **Fact on mvp-a:** decoded images are `uint8`, H×W×3, BGR (OpenCV order; MVP-A D-002).
  `LoadedImage.rgb` gives an RGB copy. Colour maths runs in linear sRGB / CIE Lab (D65),
  computed in `float64`.
- **Proposal:** keep uint8 BGR as the interchange type for v1, and add `ImageBuffer` metadata
  (colour space, bit depth, orientation-applied flag, source provenance) in
  `CORE_IMAGE_CONTRACT.md` §2. 16-bit and float pipelines (RAW, HDR, scientific TIFF) come in a
  later wave through an explicit `dtype` policy. They are never silently downcast without a
  recorded note (MVP-A already records 16→8 reduction).

## 5. Execution model

- **CPU-first.** All core algorithms run on CPU with NumPy/OpenCV. The ML runtime default is
  ONNX Runtime CPU EP (see `MODEL_ADAPTER_ARCHITECTURE.md` §5).
- **GPU optional.** The user selects a GPU through `Runtime(providers=[...])`. GPU is never
  required by a test, and every GPU path has a CPU reference result for equivalence tests.
- **Threads.** The library does not create a thread pool by default. It honours the OpenCV and
  ONNX Runtime thread settings passed in an `ExecutionConfig` (proposal). Batch APIs
  process sequentially unless `workers` is given. Workers are processes, not threads, for
  pickle-free isolation of native crashes (proposal; measured in the benchmark gate).
- **Determinism.** Classical results are deterministic for a pinned dependency set. Golden tests
  use numeric tolerances, because resampling and decoding may differ by ±1 code value across
  library versions (AIDatasetKit lesson 8; prior study `06`).
- **Deadlines.** Cooperative deadlines checked at safe points. A nested deadline can only
  shorten the outer one (AIDatasetKit `core/timeout.py` pattern).

## 6. Extras (installation tiers, proposal)

| Extra | Adds | Licence class | Wave |
|---|---|---|---|
| (core) | numpy, opencv-python-headless, pillow | permissive | MVP-A |
| `heif` | pillow-heif | BSD wrapper, LGPL libheif, HEVC patents | owner decision AII-OD-07 |
| `pdf` | pypdfium2 | permissive | W3 |
| `color` | colour-science (reference spectral data, CCT, chromatic adaptation) | BSD-3 | W2 (optional; core colour maths stays dependency-free) |
| `onnx` | onnxruntime | MIT | W4 |
| `ocr` | `onnx` + Tesseract binding (tesserocr or pytesseract) | Apache/MIT | W5 |
| `similarity` | `onnx` + faiss-cpu or hnswlib | MIT/Apache | W6 |
| `openvino` | openvino | Apache-2.0 | later, optional |
| `dev` | pytest, ruff, mypy, hypothesis | — | now |

There is no `all` extra that pulls in restricted-licence components. AGPL/GPL/NC components are
never extras of this package (`08` §2).

## 7. Cross-cutting concerns

| Concern | Where specified |
|---|---|
| Error taxonomy, error codes, result types, schema versions | `CORE_IMAGE_CONTRACT.md` |
| Limits, threat model, privacy, OCR prompt-injection | `SECURITY_AND_RESOURCE_MODEL.md` |
| Model registry, checksums, licences, runtimes | `MODEL_ADAPTER_ARCHITECTURE.md` |
| Public functions, facade, stability levels | `PUBLIC_API_DESIGN.md` |
| Tests, benchmarks, releases | `docs/cto/TEST_STRATEGY.md`, `BENCHMARK_STRATEGY.md`, `RELEASE_STRATEGY.md` |

## 8. Consistency with MVP-A (read-only review of `mvp-a` @ `18c665e`)

| MVP-A fact | Architecture position |
|---|---|
| Packages `core, io, quality, geometry, color, context`, facade `analyze`, `evaluate` | Adopted as L0, L1, L2, L4 above. No renames proposed |
| Exceptions `AIImageKitError` → `ImageLoadError`… `InvalidParameterError(ValueError)` | Adopted. Proposal adds a stable `code` attribute and a `ResourceLimitError` base with uniform fields (`CORE_IMAGE_CONTRACT.md` §4). The change is additive |
| `LoadLimits(max_bytes, max_width, max_height, max_pixels, allowed_formats)` | Adopted. Proposal extends it with frames, deadlines, temp storage and batch (`SECURITY_AND_RESOURCE_MODEL.md` §3) as a separate `ResourceLimits`, keeping `LoadLimits` as is |
| `Measurement(value, limit, verdict)`, `Verdict` pass/fail/not_measured, `worst()` | Adopted as the evidence primitive for every classical check |
| VisualContext schema 1.0.0, JSON Schema file plus a structural validator in code | Adopted. Proposal: one source of truth. Generate the schema file from code and test that they are equal (MVP-A already tests "file == code") |
| OpenCV pinned `==4.10.0.84` | **Conflict with security floor**: CVE-2025-53644 (fixed in 4.12.0; NVD lists 4.10.0 and 4.11.0 as affected). Defect AII-DEF-001 |
| Own `docs/DECISION_LOG.md` (D-001…D-017) and `docs/CAPABILITY_MATRIX.md` on mvp-a | Two registers would be two sources of truth. Proposal AII-OD-04: on merge, import MVP-A decisions as `AII-D-1xx` rows into `docs/cto/DECISION_LOG.md` and its matrix rows into `docs/cto/CAPABILITY_MATRIX.csv`, then delete the duplicates |
