# AIImageKit

**One call from a photo to a structured, explainable verdict: is it sharp, well exposed,
glare-free, where is the plane, and what colour is the light.**

[![CI](https://github.com/mohammed0115/AIImageKit/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/mohammed0115/AIImageKit/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)

New here? Read the **[User Guide](docs/USER_GUIDE.md)**: install, quick start, task recipes,
how to decide accept or retake, errors and FAQ.

## Why AIImageKit

- **Safe loading of untrusted images**: format allow-list, byte / dimension / pixel / frame
  limits checked before decoding, decompression-bomb guard, EXIF orientation, ICC to sRGB.
- **Measurable quality verdicts**: blur (with motion direction), exposure, glare and noise,
  each reported as a value, the limit it was judged against, and `pass` / `fail` /
  `not_measured`. Every limit is a parameter.
- **Geometry**: ArUco markers, plane pose, quadrilateral detection, rectification and
  pixels per millimetre.
- **Colour without a chart**: illuminant estimation and white balance from a neutral surface
  or scene statistics, CIELAB and CIEDE2000, region colour; optional chart correction when
  you need absolute colour.
- **Enhancement for display**: deterministic denoising and exposure correction with a
  record of every step; kept apart from analysis, which always measures the original.
- **One structured result for apps and AI agents**: a versioned, JSON-serialisable
  `VisualContext` with stable finding codes, a JSON Schema and a validator.
- **Privacy of metadata**: reports *which* metadata a file carries (e.g. GPS), never the values.
- **No network, no model downloads**: pure NumPy, OpenCV (headless) and Pillow; deterministic,
  thread- and process-safe.

## Install

```bash
pip install "aiimagekit @ git+https://github.com/mohammed0115/AIImageKit.git@dd684af4f43a2339dfc22c7cc461c2153ae223cb"
```

Python 3.11 to 3.13. Depends on `opencv-python-headless` (do not install `opencv-python`
alongside it). HEIC/HEIF and AVIF are not supported: convert to JPEG or PNG first. A release
tag will follow.

## Quick start

```python
import aiimagekit as aik

ctx = aik.analyze("photo.jpg")  # path, bytes, binary stream or uint8 BGR array
print(ctx.verdict.value, "|", ctx.summary())

for f in ctx.findings:  # stable codes, e.g. quality.blur, quality.glare
    print(f.code, f.severity.value, f.message)

d = ctx.to_dict()  # JSON-ready, schema "aiimagekit.visual_context" 1.x
print(d["quality"]["blur"]["score"], d["quality"]["exposure"]["mean_luma"])
```

Decide from finding codes and per-check verdicts, not from the top verdict alone;
`not_measured` is not a pass. See [Deciding accept or retake](docs/USER_GUIDE.md#5-deciding-accept-or-retake).

## Capabilities

| Package | What it does |
|---|---|
| `aiimagekit.io` | `load_image`: allow-list, resource limits, bomb guard, EXIF orientation, ICC to sRGB, metadata presence flags |
| `aiimagekit.quality` | blur (re-blur score, direction), exposure, glare, noise; `QualityThresholds` |
| `aiimagekit.geometry` | ArUco detection, plane pose from a marker layout, homographies, pixels per unit, quad detection, rectification |
| `aiimagekit.color` | sRGB/Lab, CIEDE2000, region colour, white-reference check, chart-free illuminant estimation and white balance, optional chart correction |
| `aiimagekit.enhance` | for display, never measured on: `denoise` (non-local means, bilateral, Gaussian), `correct_exposure` (auto gamma, CLAHE on L*, hue-preserving stretch), `enhance` pipeline (white balance -> denoise -> exposure); deterministic, before/after measurements |
| `aiimagekit.dataset` | `index_dataset`: index a folder of images (SHA-256 ids, labels and splits from folders or a CSV/JSONL manifest, header facts, problems with stable codes); JSONL/CSV export. `check_dataset`: decode every image, perceptual-hash near-duplicates, `group_id` per image, leakage between splits, label conflicts, per-label balance, size and quality numbers. `build_records`: one row per image with classical features and column roles (`records.csv` + `schema.json`) for tabular training; not imported by `import aiimagekit` |
| `aiimagekit.features` | classical image features with a fixed length: colour (CIELAB), texture (LBP), edges, HOG, size; not imported by `import aiimagekit` |
| `aiimagekit.context` | `VisualContext`, `FINDING_CODES`, `JSON_SCHEMA`, `validate_context` |
| `aiimagekit.evaluate` | run over a folder of your own photos with human expectations (local only) |
| `aiimagekit.core` | error classes and `ERROR_CODES`, `LoadLimits`, `Verdict`, `Measurement` |

Per-capability status and test evidence: [docs/CAPABILITY_MATRIX.md](docs/CAPABILITY_MATRIX.md).

## Documentation

- [User Guide](docs/USER_GUIDE.md): start here
- [Integration](docs/INTEGRATION.md): using the library from a web service
- [Known limitations](docs/limitations.md): read before relying on any threshold
- [VisualContext JSON Schema](docs/visual_context.schema.json)
- [Dataset index JSON Schema](docs/dataset_index.schema.json)
- [Dataset QA JSON Schema](docs/dataset_qa.schema.json)
- [Records sidecar JSON Schema](docs/records.schema.json)
- [Changelog](CHANGELOG.md)

## Project status

**Alpha, 0.1.0a1.** The code has been independently reviewed and every capability is
validated against ground truth on synthetic images (CI on Linux, Windows and macOS, Python
3.11 to 3.13). Calibration on real photographs is still pending: default thresholds are
provisional, and chart-free colour is relative, not absolute. Python APIs may still change
before 1.0; the `VisualContext` schema changes only additively within major version 1.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
ruff check . && ruff format --check . && mypy
```

## Licence

Apache-2.0 (see [LICENSE](LICENSE)). Open source and general purpose.
