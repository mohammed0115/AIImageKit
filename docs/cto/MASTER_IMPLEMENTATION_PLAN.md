# Master Implementation Plan

| Field | Value |
|---|---|
| Status | **PROPOSED** (AII-D-013). Only MVP-A is authorised (AII-D-002). Every later wave needs an owner/CTO GO recorded in `DECISION_LOG.md` |
| Denominator | 95 atomic capabilities in `CAPABILITY_MATRIX.csv`. This is a **proposed denominator, not a final one**: it is frozen per wave at that wave's GO and may change only by a decision |
| Dependencies | `MASTER_DEPENDENCY_GRAPH.md` |
| Acceptance | `ACCEPTANCE_CRITERIA.md` |

## 1. Waves

| Wave | Name | Capabilities (matrix ids) | Entry gate | Exit gate (summary) | Authorised? |
|---|---|---|---|---|---|
| MVP-A | Classical MVP | IO-01…06, QA-01…05, GE-01…05, CO-01…06, CX-01…03 | AII-D-002 | branch reports done; needs independent review + real-photo run + AII-DEF-001 fix | **YES (in progress on `mvp-a`)** |
| W0 | Research approval | this branch | CTO-AII-001 | owner approves the research; ChatGPT review recorded | pending (this report) |
| W1 | Hardening and foundations | CORE-01…05, CORE-07, IO-07…09, CX-04, OPS-01…03; merge mvp-a registers (AII-D-010); OpenCV floor (AII-D-009) | W0 + MVP-A merged | CI matrix green; fuzz 0 escapes; benchmark baseline JSON; mypy strict 0 | no |
| W2 | Classical extension | QA-06…09, GE-06…10, CO-07…11, TX-01…05, ME-01 | W1 | gold sets GS-Q/GS-G/GS-C collected; acceptance per row | no |
| W3 | Datasets, privacy, hashing, I/O extras | IO-10, PR-01/02, HS-01/02, DS-01/02, CORE-06 | W1 | scenario E and H pass; AIDatasetKit cross-venv test green | no |
| W4 | Model infrastructure (no task models yet) | MD-01…06 | W1 + AII-OD-02, AII-OD-03 | registry contract tests; tampered model refused; no downloads | no |
| W5 | OCR (Arabic + English) and PDF pages | OCR-01…08, DOC-03, QA-10 (research) | W4 + GS-OCR (AII-OD-10) + AII-OD-08/09 | engine chosen on GS-OCR CER; bidi tests 100 % | no |
| W6 | Embeddings and visual search | EMB-01/02, SIM-01…03 | W4 | recall targets; licence review | no |
| W7 | Detection and segmentation | DET-01, SEG-01 | W4 | mAP/IoU and CPU latency recorded; licence review | no |
| W8 | Advanced/research | GE-11, DOC-01/02, DET-02, SEG-02, DS-03 | per item | per item | no |

## 2. Critical path

MVP-A merge → **W1** (error/limit contracts, CI, benchmark baseline) → **W4** (model
registry) → **W5** (OCR on owned Arabic gold set). The longest lead times are outside the code:
the **Arabic gold set** (AII-OD-10) and the **real-photo labels** (AII-OD-15). These should
start at W0 approval. There is no physical colour chart (owner decision OD-B): the colour work
of the next wave is chart-free calibration (white/grey reference surface, illuminant
estimation, white balance); chart correction stays optional.

## 3. Parallel workstreams (each in its own worktree, with file ownership frozen at wave GO)

| Stream | Can run in parallel with | Owns |
|---|---|---|
| S1 classical extension (W2) | S2, S3 | `quality/`, `geometry/`, `color/`, `texture/`, `measure/` |
| S2 datasets/privacy/hashing (W3) | S1, S3 | `hashing/`, `privacy/`, `datasets/`, `interop/`, `io/extras` |
| S3 model infrastructure (W4) | S1, S2 | `models/` |
| S4 gold sets and evaluation (owner + CTO) | all | `real_data/` (git-ignored), datasheets in `docs/evidence/` |
| Shared, owned by the integration owner only | — | `core/`, `__init__`, `context/` schema, CI, `CAPABILITY_MATRIX.csv`, `DECISION_LOG.md` (AIDatasetKit D028 lesson) |

Benchmarks never run in parallel with other heavy work (AIDatasetKit lesson 7).

## 4. Effort (order of magnitude, not a commitment)

No figure here is measured. The prior study (branch `cto-aii-001-foundation-docs`,
`IMPLEMENTATION_TIME_ESTIMATE.md`) estimated roughly 6 months for its larger G0–G15 plan.
This plan does not restate those numbers. It proposes re-estimating after W1, using W1's
actual velocity.
