# Technical Debt Register

| Field | Value |
|---|---|
| Policy | Debt is registered and never hidden. AIDatasetKit lesson: start strict and never introduce a type-check baseline (its 112-error mypy baseline took several remediation waves to clear) |

| ID | Debt | Origin | Impact | Plan |
|---|---|---|---|---|
| AII-TD-01 | VisualContext validator is structural and hand-written; the JSON Schema file is kept equal by a test. Two representations remain | mvp-a CX-02 ("validator is structural, not full JSON Schema") | schema drift risk (AIDatasetKit pitfall 3) | W1: generate the schema from code types, or validate with a single schema source |
| AII-TD-02 | Tests are not type-checked (4 local ignores) | MVP-A D-017 | low | W1: include tests in mypy with a narrow config |
| AII-TD-03 | No lens-distortion model, yet measurement outputs exist | mvp-a c4 limitation | measurement bias at image edges | W2 GE-06/07, GE-08 |
| AII-TD-04 | Provisional thresholds (blur 0.45, glare 1 %, white-reference limits) | MVP-A D-007/D-009 | false verdicts on real photos | calibrate on GS-Q/GS-C (W2) |
| AII-TD-05 | Alpha dropped rather than composited | mvp-a a7 | wrong colours for transparent PNGs | W1: composite on a declared background, recorded |
| AII-TD-06 | Research scripts (`scripts/research/`) are stdlib, one-off and untested | this branch | low | keep out of the package; re-run per research refresh |
| AII-TD-07 | Some ecosystem facts could not be re-fetched on 2026-12-04 because of network failures: OpenCV latest version, pillow-heif, imageio, pdf2image, usearch, fiftyone, the OpenAI CLIP model card, ImageNet terms, IQA dataset terms, the ISO 12233 edition | this branch | conclusions marked [UNVERIFIED] | re-run `pypi_snapshot.py` and the listed fetches at the W0 review |
