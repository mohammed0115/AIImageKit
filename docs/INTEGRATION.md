# Consuming AIImageKit from an application (e.g. a Django service)

AIImageKit knows nothing about its consumers. An application depends on it like on any other
package and owns all business meaning (which product, which session, what to do on FAIL).

## Install

The repository is public, so install over HTTPS (no SSH key or deploy key needed in CI or
in a container build). Pin to a release tag, or to a full commit SHA until a tag exists;
nothing is published on PyPI.

```toml
# consumer pyproject.toml
dependencies = ["aiimagekit @ git+https://github.com/mohammed0115/AIImageKit.git@<tag-or-sha>"]
```

```bash
pip install "aiimagekit @ git+https://github.com/mohammed0115/AIImageKit.git@<tag-or-sha>"
uv add "aiimagekit @ git+https://github.com/mohammed0115/AIImageKit.git@<tag-or-sha>"
```

**Docker:** pip and uv run the `git` command to fetch a `git+https` dependency, and slim
base images (for example `python:3.12-slim`) do not include it. Install it in the build
stage that resolves dependencies (it is not needed at runtime):

```dockerfile
FROM python:3.12-slim AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
# ... pip install / uv sync here ...
```

Without it the install fails with an error saying that `git` could not be found.

The consumer inherits the pins `opencv-python-headless>=4.12.0.88,<4.14`, `numpy>=2,<3`,
`pillow>=11,<14`. If the consumer already pins a different OpenCV build, align first (D-003, D-018).

## Pattern for a web upload (framework-neutral)

```python
import aiimagekit as aik

LIMITS = aik.LoadLimits(max_bytes=25 * 1024 * 1024, max_pixels=40_000_000)
CONFIG = aik.AnalysisConfig(limits=LIMITS)  # build once, reuse (immutable)


def handle_upload(uploaded_file) -> dict:
    try:
        ctx = aik.analyze(uploaded_file, CONFIG)  # binary stream, bytes or path
    except aik.ImageTooLargeError:
        return {"error": "too_large"}  # map to HTTP 413 in the view
    except aik.UnsupportedFormatError:  # includes HEIC/HEIF and AVIF (D-041)
        return {"error": "unsupported_format"}  # HTTP 415
    except aik.AIImageKitError:
        return {"error": "unreadable_image"}  # HTTP 400
    return ctx.to_dict()  # store as JSON; schema_version inside
```

- Run `analyze` in a worker (Celery or similar) for large photos; it is CPU-bound, pure,
  deterministic and holds no global state, so it is safe in threads and processes.
- Store `ctx.to_dict()` as JSON; check `schema_version` major == 1 when reading it back
  (`aik.validate_context`).
- Map `findings[].code` (stable identifiers, `aiimagekit.context.FINDING_CODES`) to the
  application's own user messages and languages; the library's `message` texts are English
  diagnostics, not UI copy.
- Thresholds belong to the consumer: pass `QualityThresholds`, `CalibrationThresholds`, etc.
  per use case; do not rely on library defaults for business decisions until they are
  validated on the consumer's own photos (`aiimagekit.evaluate` harness, run locally).

## What a capture-style consumer would need to switch to the library

| Consumer need | Library API |
|---|---|
| per-frame blur / clipped highlights / exposure | `assess_quality` (`blur.score`, `exposure.highlights`, `exposure.mean_luma`) |
| glare share of a surface | `AnalysisConfig(glare_region=mask_or_rect)` (fraction relative to the region), or `assess_glare` on the rectified surface (`rectify_plane`); `max_fraction` |
| light, matte subjects without false glare | default since D-039 (a clipped core is needed); see user guide 4.2 |
| save or forward uploads without GPS / device metadata | `save_clean` / `strip_metadata` (upright, ICC kept) |
| CIEDE2000 | `aiimagekit.color.delta_e_2000` |
| chart calibration with dE limits (optional, OD-B) | `calibrate_from_image` + `CalibrationThresholds` |
| marker pose / board quad | `detect_markers` + `estimate_plane_pose`, `detect_quad` |
| board-mm to pixel scale | `aiimagekit.geometry.local_scale` |
| white-paper checks and sample colour | `check_white_reference`, `measure_region` |
| colour without a chart (default; relative, not absolute) | `white_balance(image, reference_region=...)` on white/grey paper, or `estimate_illuminant`; in `analyze`: `AnalysisConfig(white_balance=WhiteBalanceSettings(...))`, read `color.white_balance` and `color.accuracy` |

Not provided (stays in the consumer): video tracking, mosaicking, coverage maps, the
"capture complete" gate, products/sessions/UI.

## Image records for a downstream tabular library (`aiimagekit.records` 1.0.0)

`aiimagekit.dataset.build_records` (user guide 4.10) writes a folder with `records.csv`, a
sidecar `schema.json` and, optionally, `records.parquet`. This is the contract a library
that trains on tables can rely on, without importing AIImageKit (and without AIImageKit
importing it):

1. **Read `schema.json` first** and check it: `schema == "aiimagekit.records"`, major
   `schema_version == 1`. Its JSON Schema is [`records.schema.json`](records.schema.json);
   in Python, `aiimagekit.dataset.validate_records_schema` adds the rules a JSON Schema
   cannot state simply (below).
2. **Check the data file.** `files.csv.name` is a plain file name in the same folder, and
   `files.csv.sha256` / `files.csv.bytes` must match it; `rows` is the number of data rows.
   `files.parquet` is a file name or `null` (the Parquet file holds the same columns, with
   text not escaped).
3. **Use each column by its role, never by its name or position.** `columns` lists every
   column in file order with `name`, `role`, `dtype` (`string`, `float64`, `int64`,
   `bool`), `nullable`, `description`, and for features `family` and `normalisation`.
   Roles form a closed set:

   | Role | Meaning | May be a model input? |
   |---|---|---|
   | `id` | row key (exactly one column) | no |
   | `path` | where the image file is (at most one) | no |
   | `target` | what to predict (at most one) | it is the label |
   | `group` | rows of one group must stay in one fold (at most one) | no; pass it as the group column |
   | `split` | the producer's own train/val/test assignment (at most one) | no |
   | `feature` | model inputs (exactly the columns named `feat.*`; `float64`) | **yes, these only** |
   | `qa` | checks for filtering rows (status, verdicts, quality numbers, flags) | no |
   | `meta` | facts about the file (format, size, hash) | no |

   A loader that treats "every column except the target" as features would train on file
   ids, paths and capture facts: a model can then learn which file or which camera, not
   what is in the image. Select `role == "feature"`, take `role == "target"` as the target
   and `role == "group"` as the group column for cross-validation (grouped k-fold), so
   identical and near-identical images never straddle folds. Unknown roles must be
   refused, not guessed (a new role is a MAJOR schema change).
4. **Parse the CSV by the sidecar's `csv` block:** UTF-8 without BOM, comma, double-quote
   quoting, header row equal to the column names, empty cell = null (only where
   `nullable`), booleans `true`/`false`, floats in Python `repr` form (finite, rounded to
   6 decimals for the extracted features). Text cells that start with `=`, `+`, `-`, `@`,
   tab, carriage return or an apostrophe carry one extra leading apostrophe (formula
   injection guard); remove exactly one leading apostrophe from `string` cells. Numeric
   cells are never escaped.
5. **Respect the caveats.** `caveats` (stable codes `records.*`) and `next_steps` are plain
   language for a person; `excluded` counts the images left out by status;
   `index_truncated` / `qa_truncated` mean the table is incomplete.
   `index_fingerprint` ties the table to the dataset index it was built from.

What a consumer should not assume: the features are classical (colour, texture, edges,
HOG), comparable only between files written with the same `settings.features`; deep
embeddings are not part of version 1. The producer version is in `producer.version`;
the same records give byte-identical files for the same library and OpenCV build.
