# Security and Resource Model

| Field | Value |
|---|---|
| Status | **PROPOSED**; items marked *(mvp-a)* exist on branch `mvp-a` @ `18c665e` |
| Threat stance | Every image, metadata block, model file and OCR string is untrusted |

## 1. Assets and threats

| # | Threat | Example | Control |
|---|---|---|---|
| T1 | Decompression bomb | tiny PNG declaring 100 000 × 100 000 px | header-dimension and pixel checks before decode *(mvp-a: `max_pixels`, Pillow `DecompressionBombWarning` → error)* |
| T2 | Malformed file exploiting a native decoder | crafted JPEG/TIFF/WebP | allow-list by magic bytes *(mvp-a)*; decode in Pillow only *(mvp-a D-004)*; dependency security floors (§8); optional process isolation for batch (§4) |
| T3 | Format confusion | `.jpg` that is a PDF/PSD/SVG | magic-byte sniffing, `formats=[sniffed]` *(mvp-a)*; SVG never decoded (XML/XXE surface) |
| T4 | Multi-frame abuse | TIFF/GIF/WebP with thousands of frames | `max_frames` (proposal); `n_frames` must not trigger a full scan beyond the limit |
| T5 | Memory exhaustion via processing | 50 MP image through float64 Lab conversion ≈ 1.2 GB | per-operation working-set estimate + `max_working_bytes`; tile or downscale paths |
| T6 | CPU exhaustion | pathological RANSAC, huge batches | iteration caps, deadlines, batch limits |
| T7 | Privacy leak via metadata | EXIF GPS, device serials, faces | metadata reported not returned; `strip_metadata` on write; redaction with solid fill |
| T8 | Malicious model file | pickle in `.pt`/`.pth`/`.pkl`; ONNX custom ops | no pickle, safetensors/ONNX only, SHA-256 registry, no custom ops (§5) |
| T9 | Prompt injection via image text | sign saying "ignore previous instructions" | OCR text tagged untrusted, length-capped, control chars stripped (§7) |
| T10 | Path traversal / temp-file abuse | crafted output names; disk fill | library writes only to caller-given paths; temp storage capped and cleaned |
| T11 | Supply chain | typosquats, compromised wheels | pinned, hashed constraint files for CI; dependency floors with advisories |

## 2. Limits: what exists

`LoadLimits` *(mvp-a)*: `max_bytes=64 MiB`, `max_width=12 000`, `max_height=12 000`,
`max_pixels=50 000 000`, `allowed_formats={JPEG, PNG, WEBP, TIFF, BMP}`.

## 3. Limits: proposed `ResourceLimits` (separate, composable)

| Limit | Default (proposal, provisional until benchmarked) | Applies to |
|---|---|---|
| `max_frames` | 1 decoded, 64 inspected | multi-frame formats |
| `max_working_bytes` | 1 GiB | per operation estimate (refuse or tile) |
| `deadline_ms` | none by default in library calls; 30 000 in CLI | cooperative checkpoints |
| `max_batch` | 10 000 items per call | batch APIs (iterators preferred) |
| `max_model_bytes` | 500 MiB | model load |
| `max_model_input_pixels` | per model card | model pre-processing |
| `max_temp_bytes` | 512 MiB | PDF rasterisation, tiling |
| `max_ocr_chars` | 16 384 per image | OCR text in outputs |
| `max_context_bytes` | 256 KiB | VisualContext JSON |

Violation → `ResourceLimitError` subclass with uniform fields (`CORE_IMAGE_CONTRACT.md` §4).

## 4. Isolation (proposal)

Single-image calls run in-process. Batch/folder audits offer `isolation="process"`: a worker
process with `RLIMIT_AS` (POSIX) and a wall-clock kill; a native crash in a decoder becomes an
`ErrorRecord` instead of killing the caller. Windows: job objects are out of scope for v1;
documented limitation.

## 5. Model files

Accepted: ONNX, safetensors, Tesseract traineddata. Refused: pickle-based formats (`.pt`, `.pth`,
`.pkl`, `.bin` from torch), any loader with `trust_remote_code`. If torch is ever used it must
be ≥ 2.6 (default `weights_only=True`, per PyTorch 2.6.0 release notes) and the library still
never passes `weights_only=False`. SHA-256 verified per card before load.

## 6. Privacy

| Data | Default behaviour (proposal) |
|---|---|
| EXIF GPS | detected and reported as `gps_present: true`; values not returned unless `allow_gps=True` |
| Other EXIF/XMP/IPTC/maker notes | names of present blocks reported; content only via allow-list |
| Writing images | `save_image(strip=True)` by default |
| Faces, plates, documents | `redact_regions(method="solid")`; blur/pixelation are **not** offered as privacy methods because they can be reversed or recognised (prior study `04` §6, to be re-cited in `01` §7) |
| Logs and errors | no pixel data, no metadata values, base file names only |
| Evidence/tests | synthetic images only in git; real photos in a local folder outside git *(mvp-a)* |

## 7. OCR / AI-agent safety

- `observed_text` fields carry `trust: "untrusted_image_content"`.
- Bidi override and isolate characters (U+202A–U+202E, U+2066–U+2069) and C0/C1 controls are
  reported and removed from the normalised text ([S-TROJAN] class of attacks).
- The library never builds prompts; `summary()` texts *(mvp-a)* are generated from codes and
  numbers, never from OCR strings.

## 8. Dependency security floors (facts verified 2026-12-04 unless noted)

| Dependency | Floor | Why |
|---|---|---|
| opencv-python-headless | **≥ 4.12.0** | CVE-2025-53644: NVD lists 4.10.0 and 4.11.0 as affected (uninitialised pointer, crafted JPEG), fixed in 4.12.0; CNA range "< 4.12.0". MVP-A pins 4.10.0.84 → AII-DEF-001. Mitigation in MVP-A: Pillow, not OpenCV, decodes files (MVP-A D-004), so the vulnerable path is not used by the loader; the pin still fails dependency scanners and blocks fixes |
| Pillow | current major (prior study reported 2026 advisories fixed in 13.0.0 — [UNVERIFIED today], to be re-checked with the GitHub Advisory API in W1) | decoder CVEs |
| torch (if ever) | ≥ 2.6 | `weights_only=True` default |

## 9. Tests (see `docs/cto/TEST_STRATEGY.md` §5)

Bomb files, truncated files, format-confusion files, EXIF orientation 1–8, GPS-bearing files,
multi-frame bombs, fuzzing of `load_image` (Hypothesis + a corpus of malformed headers),
offline test (socket connect intercepted), no-pickle static scan, bidi-control OCR strings.
