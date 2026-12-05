# Consumer Integration (downstream applications as consumers only)

| Field | Value |
|---|---|
| Status | **PROPOSED**. No downstream application is changed by this repository; each application's own team decides adoption |
| Boundary | AIImageKit contains no consumer logic, names, data or code (AGENTS.md §4, owner decision OD-D). This document describes the dependency direction and the hand-off, nothing more |
| Prior work | MVP-A `docs/INTEGRATION.md` and `docs/PROVENANCE.md` on branch `mvp-a` already map the needs of a downstream application to generic APIs; this document is consistent with them and does not duplicate the mapping |

## 1. Dependency direction

```
Downstream application (owns: sessions, products, capture flow, user-facing messages and
      languages, business thresholds per use case, storage)
   │  depends on (pinned git SHA or package index; owner decision AII-OD-05)
   ▼
AIImageKit (generic: load, quality, geometry, colour, context)
```
AIImageKit never imports a consumer, never knows product codes, and is tested without any
consumer.

## 2. What a consumer uses (generic capabilities only)

| Consumer need (generic form) | AIImageKit capability (matrix id) |
|---|---|
| Safe upload handling | IO-01…IO-07 (`load_image`, limits) |
| Reject blurred / badly exposed / glare-heavy photos | QA-01…QA-05 (`assess_quality`) |
| Rectify a planar sample using markers; px-per-mm | GE-01…GE-05 |
| Colour of a region, ΔE00; chart calibration optional (OD-B) | CO-01…CO-06 |
| Agent-readable summary | CX-01 (`analyze`, VisualContext) |
| Later: texture descriptors, similarity search among samples | TX-*, SIM-* (proposed) |

## 3. Responsibilities kept in the consumer

Capture sessions, video tracking/mosaicking, product logic, mapping finding codes to its own
user messages and languages, per-use-case threshold choices, storage and privacy of its photos.

## 4. Provenance and IP rules

1. A private proof of concept owned by a third party was used by MVP-A **only as a
   requirement source** (MVP-A `PROVENANCE.md`, D-001). No code was copied; every module is a
   fresh implementation from published methods. This research branch spot-checked
   `geometry/markers.py` and `geometry/quad.py` against the proof of concept's equivalent
   geometry code: structure and corner-ordering method differ; shared parts are standard
   OpenCV API idioms. A full clean-room review is listed as risk AII-R-03, not a finding of
   copying.
2. Default thresholds inspired by third-party acceptance criteria (ΔE00 mean ≤ 3 / max ≤ 6,
   glare ≤ 1 %) need owner confirmation that they may be generic library defaults (MVP-A
   report Q1; open decision AII-OD-06).
3. Real third-party photos are used only locally in a local folder outside git for learning and
   evaluation (OD-C); no such image enters git or evidence files, and none is described by
   origin.

## 5. Hand-off checklist (for the consumer's side, informational)

Pin by SHA; call generic APIs; keep thresholds in the consumer's configuration; record
`schema_version` of VisualContext; re-tune blur thresholds on the consumer's own surfaces
(MVP-A limitation L1).
