# Benchmark Strategy

| Field | Value |
|---|---|
| Status | PROPOSED. **No benchmark numbers are claimed in this repository by this branch.** MVP-A reports one informal figure ("`analyze` on a 12 MP array, quality only: ~0.34 s"), which this strategy would re-measure under the rules below before it is cited |
| Lesson applied | AIDatasetKit G11: ≥ 3 warm repetitions, non-null RSS, large cases, the measured SHA recorded, no parallel benchmarking |

## 1. Matrix

| Axis | Values |
|---|---|
| Resolution | 1280×720 (0.9 MP), 1920×1080 (2.1 MP), 3840×2160 (8.3 MP), 4000×3000 (12 MP), 6000×4000 (24 MP) |
| Formats | JPEG (q 90), PNG, WebP. TIFF for ≥ 12 MP |
| Batch size | 1, 10, 100, 1000 images (sequential, and `workers=N` once process isolation exists) |
| Start | **cold**: new process, first call, including imports and model session creation. **Warm**: ≥ 3 repetitions after one warm-up, median and p95 reported |
| Operations | load; `assess_quality`; marker pose + rectify; chart calibration; `analyze`; later OCR, embeddings, detection per model |
| Runtime | CPU (threads = 1 and = physical cores); GPU only as an optional separate table |

## 2. Measurements per case

Wall time (median, p95), CPU time, **peak RSS** (`resource.getrusage` / `psutil` in the bench
harness only), bytes read, output size, and errors. Recorded with: package SHA, dependency
versions (numpy, opencv, pillow, onnxruntime), Python version, OS, CPU model, core count, RAM,
and whether the machine was otherwise idle.

## 3. Inputs

Inputs are generated deterministically (seeded synthetic scenes at each resolution), so runs are
reproducible and contain no client data. Real-photo benchmarks are optional and local only.

## 4. Evidence format

One JSON file per run in `docs/evidence/bench/<date>_<sha>.json` with the fields above. A
markdown summary is generated from the JSON and never hand-written.

## 5. Budgets (proposal, to be set from the W1 baseline, not before)

Budgets are expressed per megapixel and per operation, for example "warm `assess_quality`
≤ X ms/MP and peak RSS ≤ Y × image bytes". X and Y stay **blank until measured**.
