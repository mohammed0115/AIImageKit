# Risk Register

| Field | Value |
|---|---|
| Scale | Likelihood (L) and Impact (I): H / M / L |

| ID | Risk | L | I | Mitigation | Owner |
|---|---|---|---|---|---|
| AII-R-01 | **Licence contamination.** An AGPL, non-commercial or custom-licensed model or package enters the dependency tree (Ultralytics, AlbumentationsX, PyMuPDF, pyiqa, Surya weights, Nougat weights, SAM 3, DINOv3, RF-DETR plus) | M | H | P-LIC-1…6; licence row required for every dependency; no `all` extra; review at each model gate | CTO |
| AII-R-02 | **Licence drift upstream.** A licence changes after adoption (precedent: Albumentations archived, successor AGPL) | M | M | pin versions; re-check licences at every release (`RELEASE_STRATEGY.md`) | CTO |
| AII-R-03 | **Client IP and provenance.** MVP-A was informed by a client proof of concept. Code is reported as written fresh (MVP-A PROVENANCE), and a spot check found no copying, but default thresholds came from client acceptance criteria | L | H | owner confirmation (AII-OD-06); full clean-room review before the first external release | owner |
| AII-R-04 | **Arabic OCR accuracy unknown.** Only vendor figures exist; public Arabic datasets are research-restricted | H | H | owned gold set (AII-OD-10); engine choice by measured CER; Tesseract baseline | CTO + owner |
| AII-R-05 | **Bidi/visual-order corruption** of OCR text | M | H | logical-order contract; dedicated bidi tests (`07` P-AR-1) | CTO |
| AII-R-06 | **Prompt injection via image text** into downstream agents | M | H | untrusted-text tagging, control-char stripping, no OCR text in summaries | CTO |
| AII-R-07 | **Decoder vulnerabilities** in native libraries | M | H | allow-list; Pillow-only decode; security floors; process isolation for batches; fuzzing | CTO |
| AII-R-08 | **Thresholds tuned on synthetic data** fail on real photos (MVP-A limitations L1/L3/L4) | H | M | real-photo run before certification; per-task thresholds; gold sets | owner + CTO |
| AII-R-09 | **Non-independent acceptance.** CTO and implementers are the same model family | H | M | ChatGPT/human review as a release condition (AII-D-001) | owner |
| AII-R-10 | **Machine resources.** A shared, RAM-tight machine and flaky network (observed today: repeated API and network failures) | H | M | serial benchmarks; small installs; ML work on a separate machine or CI; commit in small steps | CTO |
| AII-R-11 | **Python/wheel gaps.** onnxruntime has no cp315 wheel; paddlepaddle has no cp314 wheel; colour-science and kraken require <3.15 | M | M | support 3.12–3.14; PaddleOCR via ONNX only | CTO |
| AII-R-12 | **Scope creep** into a platform (UI, training, cloud) | M | M | non-goals in `SYSTEM_ARCHITECTURE.md` §1 | CTO |
| AII-R-13 | **Public repository** with "proprietary" metadata and an undecided licence. **Closed 2026-12-05**: Apache-2.0 decided (OD-A) and applied on mvp-a | M | M | AII-OD-01 (decided) | owner |
| AII-R-14 | **HEVC patent exposure** if HEIC is supported | L | M | AII-OD-07 (defer) | owner |
| AII-R-15 | **Two documentation sets.** The prior `cto-aii-001-foundation-docs` branch and this branch diverge | M | L | AII-D-004: archive the prior branch; this set is canonical | owner |
