# Master Dependency Graph

| Field | Value |
|---|---|
| Status | PROPOSED. The node ids are the wave and capability ids from `CAPABILITY_MATRIX.csv` |

## 1. Wave graph

```
                 ┌────────────── W0 research approval (owner) ─────────────┐
                 ▼                                                          │
MVP-A (mvp-a) ──► merge ──► W1 hardening ──┬──► W2 classical extension      │
                                           ├──► W3 datasets/privacy/hash ──► scenario H (AIDatasetKit)
                                           └──► W4 model infrastructure ──┬──► W5 OCR + PDF pages
                                                                          ├──► W6 embeddings + search
                                                                          └──► W7 detection + segmentation
                                                                                     │
                                                                   W8 advanced ◄─────┘

External long-lead inputs (start at W0):
  AII-OD-10 Arabic gold set ─────────► W5
  OD-B no physical chart ────────────► W2 chart-free colour (CO-08, white/grey reference)
  AII-OD-15 real-photo labels ───────► MVP-A certification, W2 thresholds
  AII-OD-03 legal review of models ──► W5/W6/W7 exits
```

## 2. Capability-level edges (main ones)

| Capability | Depends on |
|---|---|
| everything | IO-01…IO-03 (safe load), CORE-01/02 (errors, limits) |
| QA-* | IO-03, IO-04 |
| GE-01…05 | IO-03 |
| GE-06/07 | GE-02 (boards) |
| GE-08, ME-01 | GE-03, GE-06 |
| CO-03…06 | IO-05 (sRGB), GE-05 (rectified chart) |
| TX-* | GE-05 (rectified, scale known) |
| HS-02 | HS-01 |
| DS-01 | IO-*, QA-*, HS-02, CORE-06 |
| DS-02 | DS-01 |
| MD-* | CORE-01/02 |
| OCR-* | MD-*, GE-10, QA-09 |
| DOC-01/02 | OCR-* |
| EMB-*, DET-*, SEG-* | MD-* |
| SIM-* | EMB-01 |
| CX-04 | CX-01…03, CORE-07 |

## 3. Cycle check

There are no cycles. Learned capabilities (L3) depend on classical ones (L2) and on core (L0).
Classical capabilities never depend on learned ones. This matches the layering rule in
`SYSTEM_ARCHITECTURE.md` §2. AIDatasetKit appears only as a consumer of DS-02 output, never as
a dependency.
