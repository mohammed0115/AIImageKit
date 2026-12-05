# Decision Log (single source of decisions)

| Status | Meaning |
|---|---|
| OWNER-DECIDED | Decided by the owner. Binding |
| RULE | Standing rule derived from an owner decision or the directive |
| EXECUTED | Done |
| PROPOSED | CTO proposal awaiting owner approval (or independent-reviewer comment). **Not authorised** |
| OPEN | Question for the owner |
| RECORDED | A fact recorded for traceability |

## Decisions

| ID | Date | Status | Decision | Basis / evidence |
|---|---|---|---|---|
| AII-D-001 | 2026-12-04 | OWNER-DECIDED | Governance: **an AI agent acts as CTO**; **ChatGPT is an independent advisor/reviewer**; **the owner has final authority**. The CTO agent's acceptance is not independent (same model family as implementers), so independent review stays a release condition | Owner decision 2026-12-04; `AGENTS.md` §2 |
| AII-D-002 | 2026-12-04 | OWNER-DECIDED | **Hybrid path**: MVP-A (classical, no ML models: safe loading, quality, geometry/marker rectification, colour calibration, structured visual context) is implemented now on branch `mvp-a`; research and architecture for the whole library proceed in parallel on `research/cto-aii-001`; everything beyond MVP-A stays unimplemented until the owner/CTO approve this research | Owner decision 2026-12-04 |
| AII-D-003 | 2026-12-04 | EXECUTED | Research branch `research/cto-aii-001` cut from `main` (`6b0f824`, README only); documents only; no runtime code on this branch; push of this branch only | Directive CTO-AII-001 (push of foundation documents authorised) |
| AII-D-004 | 2026-12-04 | PROPOSED | The earlier study on `origin/cto-aii-001-foundation-docs` (546a66f, 2026-12-02, written under the previous governance where ChatGPT was CTO) is treated as a secondary input, not merged. Proposal: keep it as an archive branch; this branch's documents become the canonical set | Read-only review of that branch |
| AII-D-005 | 2026-12-04 | RULE (CTO) | Single sources: bibliography only in `docs/research/01` §9; licences only in `docs/research/08`; capability status only in `docs/cto/CAPABILITY_MATRIX.csv`; decisions only here | AIDatasetKit pitfalls 3 and 6 (duplicated truth) |
| AII-D-006 | 2026-12-04 | PROPOSED | Python package and distribution name `aiimagekit` (as on mvp-a). The directive's `aidimagekit` is treated as a typo. PyPI JSON API on 2026-12-04: both names return 404 (unregistered). Registering or publishing is an owner decision (AII-OD-12) | `docs/research/03` §7; `evidence/pypi_snapshot_2026-12-04.json` |
| AII-D-007 | 2026-12-04 | PROPOSED | Learned models run on **ONNX Runtime CPU** by default; GPU and OpenVINO are optional providers; PyTorch only for offline export; no pickle | `MODEL_ADAPTER_ARCHITECTURE.md`; `08` §3 |
| AII-D-008 | 2026-12-04 | PROPOSED | Licence policy P-LIC-1…P-LIC-6 (four licence fields per model; no GPL/AGPL, share-alike or non-commercial items in core or default extras; `accept_licence` for restricted models; licence review at each model gate) | `08` §2, §8 |
| AII-D-009 | 2026-12-04 | PROPOSED | Security floor `opencv-python-headless>=4.12.0` (CVE-2025-53644). The pin `==4.10.0.84` on mvp-a (MVP-A D-003) is registered as AII-DEF-001; the fix belongs to the mvp-a stream, which must re-run its ArUco tests on the new version | NVD CVE-2025-53644; `SECURITY_AND_RESOURCE_MODEL.md` §8 |
| AII-D-010 | 2026-12-04 | PROPOSED | On merge of mvp-a, its `docs/DECISION_LOG.md` (D-001…D-017) is imported here as AII-D-101…AII-D-117 and its `docs/CAPABILITY_MATRIX.md` rows are folded into `CAPABILITY_MATRIX.csv`; the duplicates are then removed | AII-D-005 |
| AII-D-011 | 2026-12-04 | RECORDED | AIDatasetKit D-060 (2026-12-04) stated "AIImageKit starts only after AIDatasetKit is finished". AII-D-002 (owner, later the same day) started MVP-A in parallel; AII-D-002 governs for AIImageKit. No AIDatasetKit change requested | AIDatasetKit `docs/cto/DECISION_LOG.md` (read-only) |
| AII-D-012 | 2026-12-04 | PROPOSED | Python support 3.12–3.14 for the first release (latest NumPy/SciPy need ≥3.12); 3.11 kept only while MVP-A needs it (AII-OD-13) | `03` §8 |
| AII-D-013 | 2026-12-04 | PROPOSED | Master plan waves W0–W8 and gates (`MASTER_IMPLEMENTATION_PLAN.md`); capability denominator **proposed, not final** (`CAPABILITY_MATRIX.csv`) | this branch |
| OD-A | 2026-12-05 | OWNER-DECIDED | AIImageKit is a **public open-source**, general-purpose library for anyone who needs image processing. Licence **Apache-2.0**, same as its sister AIDatasetKit (`LICENSE` text copied from AIDatasetKit; pyproject `license = "Apache-2.0"`, `license-files = ["LICENSE"]`; applied on `mvp-a`). Closes AII-OD-01 | Owner decision 2026-12-05 |
| OD-B | 2026-12-05 | OWNER-DECIDED | There is **no physical colour chart**. Chart correction stays optional; the default path must not need a chart. Chart-free calibration (white/grey reference surface, illuminant estimation, white balance) is the colour work of the next wave; not implemented now. Closes AII-OD-14 | Owner decision 2026-12-05; `docs/research/06` |
| OD-C | 2026-12-05 | OWNER-DECIDED | Real client photos may be used for **local learning/evaluation only**, under the a local folder outside git; never committed, never described by origin. Answers the privacy part of AII-OD-15 | Owner decision 2026-12-05 |
| OD-D | 2026-12-05 | OWNER-DECIDED | **No text in git may name the client company or its application**, nor use scenario words that reveal the domain of origin. Consumers are described generically ("a downstream application"), use cases generically ("flat material samples", "documents", "products"). The mvp-a hygiene test stores only SHA-256 digests of the banned tokens. Earlier history is reported to the owner, not rewritten | Owner decision 2026-12-05; `AGENTS.md` §4; `docs/architecture/CONSUMER_INTEGRATION.md` |

## Open questions for the owner

| ID | Question | Recommended answer (CTO) |
|---|---|---|
| AII-OD-01 | Project licence | **DECIDED 2026-12-05 (OD-A): Apache-2.0, public open source** |
| AII-OD-02 | Approve the research and architecture, and the first post-MVP-A gate order | W1 hardening → W2 classical extension → W4 model infrastructure → W5 OCR |
| AII-OD-03 | Legal review before shipping any learned model commercially | Yes, once per model family |
| AII-OD-04 | Merge of mvp-a registers into `docs/cto` (AII-D-010) | Yes |
| AII-OD-05 | How consumers pin AIImageKit (git SHA vs private index) | Git SHA until 1.0 |
| AII-OD-06 | May thresholds inspired by client acceptance criteria be generic library defaults? (MVP-A report Q1) | Yes as documented defaults, re-calibrated on owned gold sets |
| AII-OD-07 | HEIC/AVIF support (adds pillow-heif with LGPL libheif and HEVC patent questions) | Defer; keep refusing with a clear error |
| AII-OD-08 | Tesseract system binary as an optional runtime dependency | Yes (optional extra) |
| AII-OD-09 | PDF scope: rasterise pages only (pypdfium2) vs document conversion | Rasterise only |
| AII-OD-10 | Arabic OCR gold set: source, rights, labelling | Owner-provided cleared documents + synthetic renders |
| AII-OD-11 | CI job that fetches permissive model files with checksums for integration tests | Yes, separate optional job |
| AII-OD-12 | Register/publish `aiimagekit` on PyPI | Not before 1.0 (licence decided: OD-A) |
| AII-OD-13 | Drop Python 3.11 | Yes for the first release |
| AII-OD-14 | Physical colour chart and reference data (vendor Lab or spectrophotometer) | **DECIDED 2026-12-05 (OD-B): no physical chart; chart correction optional; chart-free calibration in the next wave** |
| AII-OD-15 | Real-photo evaluation programme (who labels, which images, privacy) | Privacy **decided 2026-12-05 (OD-C)**: local only in a local folder outside git, never committed or described by origin. Open: who labels, which images (CTO: two annotators) |
