# 02 — Algorithm Catalog

| Field | Value |
|---|---|
| Date | 2026-12-04 |
| Purpose | To map each proposed capability (IDs as in `docs/cto/CAPABILITY_MATRIX.csv`) to its algorithm, scientific basis, cost and determinism |
| Status | Rows marked **mvp-a** exist on branch `mvp-a` (reported by that branch, not independently reviewed). All other rows are **proposed** |
| Keys | `[S-…]` refer to `01_SCIENTIFIC_FOUNDATIONS.md` §9 |

Cost is the asymptotic cost per image of N pixels. "Det." means deterministic for pinned
dependencies.

## IO — loading and metadata

| ID | Algorithm | Basis | Cost | Det. | Status |
|---|---|---|---|---|---|
| IO-01 | Magic-byte format sniffing; allow-list | file-format specs | O(1) | yes | mvp-a |
| IO-02 | Byte/dimension/pixel limits before decode (header parse) | decompression-bomb threat | O(1) | yes | mvp-a |
| IO-03 | Decode via Pillow with bomb warning → error | Pillow docs | O(N) | yes | mvp-a |
| IO-04 | EXIF orientation (8 cases) | EXIF/TIFF orientation tag | O(N) | yes | mvp-a |
| IO-05 | ICC → sRGB through LittleCMS (Pillow ImageCms) | ICC.1, [S-SRGB] | O(N) | yes | mvp-a |
| IO-06 | Bit-depth/alpha/multi-frame policy, recorded | — | O(N) | yes | mvp-a |
| IO-07 | Metadata presence report (EXIF/GPS/XMP/IPTC) without values | EXIF/XMP specs | O(metadata) | yes | proposed |
| IO-08 | Metadata stripping on write; safe encoder settings | — | O(N) | yes | proposed |
| IO-09 | Frame limit and bounded frame iteration | — | O(frames) | yes | proposed |
| IO-10 | Optional decoders: HEIF (owner decision), RAW (rawpy), PDF pages (pypdfium2), large-image tiling (pyvips) | vendor libs | O(N) | yes | proposed |

## QA — quality

| ID | Algorithm | Basis | Cost | Det. | Status |
|---|---|---|---|---|---|
| QA-01 | Re-blur score in 4 directions; Laplacian variance | [S-CRETE], [S-PECH], [S-PERTUZ] | O(N) | yes | mvp-a |
| QA-02 | Exposure: luma percentiles, clipped and crushed fractions | histogram statistics | O(N) | yes | mvp-a |
| QA-03 | Glare: bright, low-saturation blobs | dichromatic reflection (see `06` §1) | O(N) | yes | mvp-a |
| QA-04 | Noise σ (Immerkær, gradient-excluded) | [S-IMMERKAER] | O(N) | yes | mvp-a |
| QA-05 | Aggregated quality report with verdict | `Verdict.worst` | O(1) | yes | mvp-a |
| QA-06 | Resolution adequacy (pixels per mm on target; slanted-edge MTF later) | [S-ISO12233] | O(N) | yes | proposed |
| QA-07 | JPEG blockiness / compression artefacts | 8×8 boundary discontinuity statistics (method to be selected; no source fixed yet) | O(N) | yes | proposed |
| QA-08 | Colour cast | grey-world deviation in Lab [S-BUCHSBAUM] | O(N) | yes | proposed |
| QA-09 | Document legibility (stroke contrast, text-height estimate) | Otsu [S-OTSU] + connected components | O(N) | yes | proposed |
| QA-10 | NR-IQA (NIQE-like, research comparison) | [S-NIQE], [S-BRISQUE] | O(N) | yes | proposed (research only) |

## GE — geometry

| ID | Algorithm | Basis | Cost | Det. | Status |
|---|---|---|---|---|---|
| GE-01 | Homography fit (DLT + normalisation; RANSAC + refit) | [S-HZ], [S-RANSAC] | O(k) | seeded | mvp-a |
| GE-02 | ArUco detection with sub-pixel corners | [S-ARUCO] | O(N) | yes | mvp-a |
| GE-03 | Plane pose from a marker layout, reprojection evidence | [S-HZ] | O(k) | seeded | mvp-a |
| GE-04 | Dominant quadrilateral (Otsu both polarities, TLS lines) | [S-OTSU] | O(N) | yes | mvp-a |
| GE-05 | Rectification; local scale (Jacobian) | [S-HZ] | O(N_out) | yes | mvp-a |
| GE-06 | Camera calibration from board views | [S-ZHANG00] | O(views·k) | yes | proposed |
| GE-07 | Lens undistortion (radial/tangential model) | [S-ZHANG00] | O(N) | yes | proposed |
| GE-08 | Uncertainty propagation for lengths/areas | [S-GUM] | O(k) | yes | proposed |
| GE-09 | Planarity/out-of-plane check | reprojection residual statistics | O(k) | yes | proposed |
| GE-10 | Document deskew | projection profiles or Hough lines [S-CANNY] | O(N) | yes | proposed |
| GE-11 | Feature matching and alignment (stitching aid) | [S-ORB], [S-LOWE04] | O(N) | seeded | proposed (later) |

## CO — colour

| ID | Algorithm | Basis | Cost | Det. | Status |
|---|---|---|---|---|---|
| CO-01 | sRGB ↔ linear ↔ XYZ ↔ Lab (D65), hex | [S-SRGB], [S-CIE15] | O(N) | yes | mvp-a |
| CO-02 | ΔE00, ΔE76 | [S-CIEDE2000] | O(1) per pair | yes | mvp-a |
| CO-03 | Chart sampling; correction diagonal/3×3/affine in linear RGB; leave-one-out | least squares | O(patches) | yes | mvp-a |
| CO-04 | Region colour (linear-light mean → Lab), spread, clipping | [S-SRGB] | O(region) | yes | mvp-a |
| CO-05 | White-reference check (cast C\*, L\*, uniformity) | [S-CIE15] | O(region) | yes | mvp-a |
| CO-06 | Calibration report with verdict | thresholds | O(1) | yes | mvp-a |
| CO-07 | Root-polynomial correction | [S-FINLAYSON15] | O(patches) | yes | proposed |
| CO-08 | Illuminant estimation without chart | [S-BUCHSBAUM], [S-GIJSENIJ] | O(N) | yes | proposed |
| CO-09 | Dominant colours (seeded k-means in Lab) | — | O(N·k·iter) | seeded | proposed |
| CO-10 | Illumination non-uniformity map | low-pass filtering | O(N) | yes | proposed |
| CO-11 | Colourfulness descriptor | [S-HASLER] | O(N) | yes | proposed |

## TX — texture (see `06` §4)

| ID | Algorithm | Basis | Status |
|---|---|---|---|
| TX-01 | RMS contrast and GLCM features at physical offsets | [S-HARALICK] | proposed |
| TX-02 | Orientation and coherence (structure tensor / Gabor energy) | [S-GABOR] | proposed |
| TX-03 | Repetition period (autocorrelation/FFT peak) | signal processing | proposed |
| TX-04 | LBP (rotation-invariant uniform) histogram | [S-LBP] | proposed |
| TX-05 | Texture distance between samples | histogram distances | proposed |

## ME, PR, HS, DS — measurement, privacy, hashing, dataset audit

| ID | Algorithm | Basis | Status |
|---|---|---|---|
| ME-01 | Distance/area on a calibrated plane with uncertainty | [S-HZ], [S-GUM] | proposed |
| PR-01 | Solid-fill redaction of regions | prior study `04` §6 (blur and pixelation are reversible) | proposed |
| PR-02 | Privacy report (GPS, faces and text found by optional models) | — | proposed |
| HS-01 | pHash (DCT) / dHash (gradient); Hamming distance | perceptual hashing literature (the Zauner thesis is not confirmed, see `01` §9) | proposed |
| HS-02 | Near-duplicate grouping (exact SHA-256 + hash threshold) | — | proposed |
| DS-01 | Folder audit: unreadable, refused, duplicates, extreme quality, size/aspect outliers | cleanvision-style checks (reference design) | proposed |
| DS-02 | Records export for AIDatasetKit | `AIDATASETKIT_INTEGRATION.md` | proposed |
| DS-03 | Label-issue hints (image side only) | [S-NORTHCUTT] | proposed (later) |

## Learned capabilities (gated; `MODEL_ADAPTER_ARCHITECTURE.md`)

| ID | Algorithm family | Basis | Candidate weights (licence class per `08`) |
|---|---|---|---|
| MD-01…MD-06 | Registry, verification, runtime, licence gate, provenance, CPU/GPU parity | — | — |
| OCR-01…OCR-08 | Tesseract LSTM; PP-OCR detection+recognition; bidi/normalisation; reading order | [S-TESS], [S-PPOCR], [S-CRNN], [S-UAX9] | Tesseract `ara`/`eng` (Apache-2.0); PP-OCRv5 (Apache-2.0) |
| DOC-01…DOC-03 | Layout regions; tables; PDF page rasterisation | [S-PUBLAYNET], [S-DOCLAYNET], [S-LAYOUTPARSER] | to be selected |
| DET-01, DET-02 | DETR-family real-time detection; open-vocabulary detection (later) | [S-DETR], [S-RTDETR] | RF-DETR N/S/M/L (Apache-2.0) |
| SEG-01, SEG-02 | Promptable segmentation; class-agnostic masks | [S-SAM], [S-SAM2] | SAM / SAM 2 (Apache-2.0) |
| EMB-01, EMB-02 | Image embeddings; image–text embeddings | [S-DINOV2], [S-SIGLIP] | DINOv2, SigLIP 2 (Apache-2.0) |
| SIM-01…SIM-03 | Exact/ANN index; search; persistence | [S-FAISS], [S-HNSW] | faiss-cpu (MIT) |
| CX-01…CX-04 | VisualContext assembly, schema, validator, agent summary | AIDatasetKit context pattern | mvp-a (CX-01…CX-03), proposed (CX-04 sections) |
