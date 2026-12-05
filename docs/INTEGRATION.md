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
| store or forward uploads without GPS / device metadata | `save_clean` / `strip_metadata` (upright, ICC kept) |
| CIEDE2000 | `aiimagekit.color.delta_e_2000` |
| chart calibration with dE limits (optional, OD-B) | `calibrate_from_image` + `CalibrationThresholds` |
| marker pose / board quad | `detect_markers` + `estimate_plane_pose`, `detect_quad` |
| board-mm to pixel scale | `aiimagekit.geometry.local_scale` |
| white-paper checks and sample colour | `check_white_reference`, `measure_region` |
| colour without a chart (default; relative, not absolute) | `white_balance(image, reference_region=...)` on white/grey paper, or `estimate_illuminant`; in `analyze`: `AnalysisConfig(white_balance=WhiteBalanceSettings(...))`, read `color.white_balance` and `color.accuracy` |

Not provided (stays in the consumer): video tracking, mosaicking, coverage maps, the
"capture complete" gate, products/sessions/UI.
