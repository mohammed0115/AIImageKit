# Scenario Catalog (A–H)

| Field | Value |
|---|---|
| Status | PROPOSED. Scenarios are generic: no consumer names, products or data |
| Use | Each wave exit runs the scenarios its capabilities touch, end to end, on synthetic data first, then on owner-provided gold sets |

| ID | Scenario | Actor and goal | Capabilities (matrix) | Pass condition (proposal) | Data | Status |
|---|---|---|---|---|---|---|
| A | **Flat material samples** | An app photographs a flat material sample beside markers and a colour chart. It wants a rectified image, a calibrated colour, texture descriptors and a capture verdict | IO-01…06, QA-01…05, GE-01…05, CO-01…06, TX-01…05, CX-01 | capture verdict matches human label (GS-Q); chart ΔE00 mean ≤ 3 after correction; texture angle within 2° on synthetic | synthetic (exists on mvp-a) → GS-Q, GS-C | MVP-A part in progress; texture proposed |
| B | **Product / scene analysis** | Describe a product or scene photo: dominant colours, colour cast, objects and regions | QA-*, CO-08/09, DET-01, SEG-01, CX-04 | dominant-colour ΔE00 ≤ 1 on synthetic; detection mAP recorded on research set; licence-clean models only | synthetic, COCO val (research) | proposed |
| C | **Measurement and calibration** | Measure a length or area on a plane with markers; know the uncertainty | GE-01…09, ME-01 | ≥ 95 % of reference lengths inside k=2 interval (GS-G); measurement refused when planarity fails | rendered scenes, GS-G | GE-01…05 in progress; rest proposed |
| D | **Arabic documents** | Read a photographed or scanned Arabic/English document into logical-order text with boxes | IO-*, QA-09, GE-04/05/10, OCR-01…08, DOC-03 | CER on GS-OCR below the threshold set at W5 GO; mixed bidi lines 100 % logical order; no presentation forms | GS-OCR (owner), synthetic renders | proposed |
| E | **Image dataset quality** | Audit a folder: corrupt, refused, duplicate, blurred, badly exposed, GPS-bearing files | IO-*, QA-*, HS-01/02, DS-01, IO-07 | ≥ 0.9 recall of injected issues; 0 crashes on a malformed-file corpus; peak RSS bounded | injected-issue folders | proposed |
| F | **Visual context for AI agents** | An agent receives a VisualContext JSON and decides next steps without seeing pixels | CX-01…04, OCR-06 | schema-valid; deterministic; ≤ 256 KiB; OCR text marked untrusted; summary never quotes OCR text | synthetic | CX-01…03 in progress |
| G | **Visual search** | Find similar images/samples by image or text query | HS-01, EMB-01/02, SIM-01…03, TX-05 | ANN recall@10 ≥ 0.95 of exact search; near-duplicate recall ≥ 0.95 at ≤ 1 % FPR | GS-DUP, permissive images | proposed |
| H | **AIDatasetKit integration** | Export image records and analyse them as a table with AIDatasetKit | DS-01, DS-02 | AIDatasetKit (unmodified, separate venv) loads and profiles the export; neither venv contains the other package | synthetic folder | proposed |

Each scenario has a "negative twin" that must fail safely, for example a hostile file, a
missing chart, a non-planar object, an illegible document, an unregistered model, or a
restricted-licence model without `accept_licence`.
