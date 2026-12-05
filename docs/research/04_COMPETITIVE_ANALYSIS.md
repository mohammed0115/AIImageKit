# 04 — Competitive and Adjacent-Product Analysis

| Field | Value |
|---|---|
| Date | 2026-12-04 |
| Method | Package facts come from `03` (PyPI snapshot). Cloud product descriptions are high-level and were **not re-verified against vendor pages today**; they are marked [UNVERIFIED] where they go beyond "a cloud image-analysis API exists". No prices are quoted |
| Purpose | To find where AIImageKit adds value and where it should not compete |

## 1. Landscape

| Category | Examples | What they are good at | Gap AIImageKit targets |
|---|---|---|---|
| General CV toolkits | OpenCV, scikit-image, Pillow, Kornia | Primitives: filters, transforms, features, decoders | They have no safety policy (limits differ between libraries; prior study `01` §0), no verdicts or evidence, and no agent-readable context. AIImageKit **uses** them rather than competing with them |
| Detection/segmentation frameworks | Ultralytics, Detectron2, MMDetection, RF-DETR, SAM family | Training and inference of learned models | Licence traps (AGPL, CC-BY-SA, custom terms) and heavy dependencies. AIImageKit would wrap only licence-clean exported models behind one adapter contract |
| OCR engines | Tesseract, PaddleOCR, docTR, EasyOCR, Kraken, Surya | Text recognition | Arabic quality not measured independently; bidi/logical-order issues; restricted weights. AIImageKit adds the normalisation contract, quality gating and evaluation |
| Dataset quality tools | cleanvision, cleanlab, FiftyOne, fastdup, imagededup | Issue finding in image datasets, UI curation | Some are licence-restricted (`08`). AIImageKit offers a small, offline, scriptable audit that exports records to AIDatasetKit (scenario E/H) |
| IQA research libraries | pyiqa (non-commercial), piq (stale) | Many FR/NR quality metrics | Licence and maintenance issues. AIImageKit offers explainable classical checks with thresholds and evidence (MVP-A) |
| Colour science | colour-science, OpenColorIO | Colorimetry reference maths, VFX pipelines | Neither gives a practical "photo plus chart → calibrated ΔE report" path; MVP-A provides one |
| Cloud vision APIs | Google Cloud Vision, AWS Rekognition, Azure AI Vision [UNVERIFIED today: product scope] | Hosted labels, OCR, faces, moderation | Network, data residency and cost. AIImageKit is offline and CPU-first by design, and does not try to match their breadth |
| Platforms | Roboflow, Voxel51 (FiftyOne Enterprise), Cleanlab Studio [UNVERIFIED today: product scope] | Labelling, training, deployment, team UIs | AIImageKit is a library, not a platform |

## 2. Positioning (engineering proposal)

AIImageKit is the **trustworthy, offline, explainable image layer** under applications and AI
agents. It has six distinguishing properties:

1. **Safe by default.** Hostile-input limits and a single error contract.
2. **Evidence-first.** Every verdict comes with value, limit and method.
3. **Calibrated measurement.** Colour and length are reported with their assumptions and
   uncertainty.
4. **Arabic-aware text.** OCR output follows a logical-order, normalised contract.
5. **Licence-clean.** Optional learned models are registered with checksums and licences.
6. **Agent-ready.** VisualContext is aligned with AIDatasetKit's analytical context.

## 3. What not to build

- A training framework, an annotation UI or a hosted service.
- Our own detector or OCR architecture. We wrap and evaluate existing permissive models.
- Generic augmentation. Albumentations (MIT) is archived and its successor is AGPL, so this
  should be revisited only if a scenario needs it.
- Medical imaging.

## 4. Threats

| Threat | Response |
|---|---|
| Cloud APIs improve and get cheaper | Stay offline-first and auditable. Offline operation is a requirement for privacy-sensitive users |
| A permissive all-in-one CV library appears | The adapter architecture allows wrapping it. Our value is the contract, the evidence and the Arabic handling |
| Licence changes upstream (as with Albumentations → AGPL successor) | Licence review at every gate (`08` P-LIC-5). Pin versions. Keep the core dependency set minimal |
