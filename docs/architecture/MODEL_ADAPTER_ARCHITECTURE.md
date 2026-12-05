# Model Adapter Architecture

| Field | Value |
|---|---|
| Status | **PROPOSED — NOT IMPLEMENTED. Not authorised** (AII-D-002: no ML until research approval) |
| Scope | How learned models (OCR, detection, segmentation, embeddings, IQA, layout) are registered, verified, loaded and run |
| Licence policy | `docs/research/08_MODEL_AND_LICENSE_REVIEW.md` (single source) |

## 1. Requirements

| ID | Requirement | Source |
|---|---|---|
| M-1 | No automatic downloads. The library never contacts a hub or URL | directive; AGENTS.md §4 |
| M-2 | Every weights file is verified by SHA-256 before load; mismatch → `ModelIntegrityError` | directive (checksums) |
| M-3 | No pickle. Accepted formats: ONNX (`.onnx`), safetensors, Tesseract `.traineddata`, PaddleOCR inference exported to ONNX | security (`SECURITY_AND_RESOURCE_MODEL.md` §5) |
| M-4 | Licence recorded per model (code, weights, data, commercial class); non-`allowed` requires `accept_licence` | `08` P-LIC-1 |
| M-5 | CPU by default; GPU only by explicit provider selection; CPU reference output for each model in tests | directive (CPU-first) |
| M-6 | Model size, input size, batch and deadline limits | directive (resource limits) |
| M-7 | Optional dependency imported lazily; missing → `MissingDependencyError(extra=...)` | AIDatasetKit registry pattern |
| M-8 | Pre/post-processing is part of the adapter and versioned with it; results identical across runtimes within a stated tolerance | reproducibility |

## 2. Components

```
ModelCard (static, in-repo YAML/JSON → frozen dataclass)          [registry data]
   id, task, version, files[{name, sha256, bytes}], input spec, output spec,
   code_licence, weights_licence, training_data_note, commercial_use, source_url,
   citation key, min_runtime_version, max_input_pixels, default_providers
ModelStore (operator-chosen directory; read-only to the library)  [where files live]
   AIIMAGEKIT_MODEL_DIR or explicit path; never ~/.cache auto-population
ModelRegistry (@register_adapter(task, card_id, requires_package=...))
   list_models(), get(card_id) → Adapter factory (lazy)
Adapter (Protocol per task)
   prepare(image) → tensors; run(tensors, runtime) → raw; decode(raw) → typed result
Runtime (ONNX Runtime default; OpenVINO optional)
   providers=("CPUExecutionProvider",), threads, memory arena flags, session cache
```

## 3. Lifecycle

1. Operator installs extra (`pip install aiimagekit[onnx]`) and **manually** places files from
   the card's `source_url` in the model store.
2. `aiimagekit models verify <file> --id <card>` (or `verify_model`) checks size, SHA-256,
   ONNX opset/IR version and input/output names against the card.
3. First use: registry → card → licence check (`accept_licence` if needed) → integrity check
   (cached by (path, mtime, size, sha256)) → `onnxruntime.InferenceSession` with
   `SessionOptions` limits → adapter.
4. Every result carries `ModelRef(id, version, sha256, runtime, providers, weights_licence)`.

## 4. Task protocols (sketch)

| Task | Input | Output type | First candidates (from research, not decided) |
|---|---|---|---|
| `ocr.detect` | BGR uint8 | polygons + scores | PP-OCRv5 det (ONNX) |
| `ocr.recognize` | line crops | text + per-char conf | PP-OCRv5 Arabic/Latin rec (ONNX); Tesseract adapter (non-ONNX, binary) |
| `detect` | BGR | boxes, labels, scores | RF-DETR N/S/M/L (Apache-2.0 sizes only), RT-DETRv2/D-FINE COCO checkpoints |
| `segment.promptable` | BGR + points/boxes | masks + scores | SAM / SAM 2 / MobileSAM (licence verify for MobileSAM weights) |
| `embed.image` | BGR | float32 vector (L2-normalised) | DINOv2 (Apache-2.0 weights) |
| `embed.image_text` | BGR / text | vectors in shared space | SigLIP 2 (Apache-2.0 weights) |
| `iqa.nr` | BGR | score | research only; pyiqa weights per metric unclear |

## 5. Runtimes

| Runtime | Role | Notes (facts from `03`/`08`) |
|---|---|---|
| ONNX Runtime CPU | **default** | MIT; CPU wheel ≈ 26 MB (PyPI manylinux size reported by the research agent); many execution providers |
| ONNX Runtime GPU (CUDA/DirectML/CoreML EPs) | optional | selected only explicitly; GPU wheel ≈ 239 MB |
| OpenVINO | optional alternative for Intel CPU/GPU/NPU | Apache-2.0 |
| PyTorch | **not a runtime dependency**; used offline only to export ONNX | keeps install small and avoids pickle |
| Tesseract | separate adapter (system binary through tesserocr/pytesseract) | Apache-2.0 incl. `ara` traineddata |

## 6. Security of model files

- ONNX files are protobufs; they do not execute Python on load, but custom-op libraries do:
  **custom op libraries are refused** (`register_custom_ops_library` never called).
- Maximum model file size per card (default 500 MB) and global (`ResourceLimits.max_model_bytes`).
- External-data ONNX files must live in the same directory; path traversal in external data
  references is refused.
- `transformers` with `trust_remote_code=True` is forbidden; HF-format models are used only after
  export to ONNX by the operator or maintainers.

## 7. Testing

Contract tests parametrised over the live registry (AIDatasetKit pattern): card completeness,
licence fields present, adapters import lazily, missing extra → `MissingDependencyError`,
tampered file → `ModelIntegrityError`, CPU golden outputs on tiny fixtures **generated by the
maintainers from permissively licensed models** (no model files in git; CI fetch is an explicit
step with checksum, run only in a dedicated job — open decision AII-OD-11).
