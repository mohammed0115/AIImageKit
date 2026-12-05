# AIImageKit

General-purpose image intelligence for Python: safe image loading, image-quality checks,
perspective geometry, colour calibration and measurement, and one structured, versioned
result (`VisualContext`) that people and AI agents can read.

Status: **0.1.0a1 (MVP-A)**. Verified on synthetic images with known ground truth only;
see `docs/CAPABILITY_MATRIX.md` and `docs/limitations.md` before relying on any threshold.

```python
import aiimagekit as aik

ctx = aik.analyze("photo.jpg")  # path, bytes, binary stream or uint8 BGR array
print(ctx.verdict, ctx.summary())
payload = ctx.to_dict()  # JSON-ready, schema "aiimagekit.visual_context" 1.x
```

Colour without a chart (the default colour path): mark a neutral surface (white or grey
paper, a grey card, a plain wall) or let a statistical method estimate the light. The
result neutralises the cast; it is **relative**, not colorimetric (see limitations L15):

```python
ws = aik.WhiteBalanceSettings(reference_region=(40, 40, 120, 80), apply_to_regions=True)
ctx = aik.analyze(
    "photo.jpg", aik.AnalysisConfig(white_balance=ws, regions={"s": (400, 300, 80, 80)})
)
ctx.to_dict()["color"]["white_balance"]  # light, cast before/after, per-method estimates

res = aik.white_balance(bgr, reference_region=(40, 40, 120, 80))  # or method="grey_edge"
balanced = res.image  # same dtype (uint8 / uint16) and BGR order; None if not applied
est = aik.estimate_illuminant(bgr, method="shades_of_grey")  # unit linear-RGB light
```

Optionally, for absolute colour, a marker board and a colour chart on the same plane (a
chart is never required; the paths above work without one):

```python
layout = aik.MarkerLayout.from_centres({0: (25, 25), 1: (215, 25), 2: (25, 155)}, side=30)
chart = aik.ColorChart.grid(
    "my-chart", reference_labs, cols=6, patch_size=20, gap=4, origin=(50, 44)
)
cfg = aik.AnalysisConfig(marker_layout=layout, chart=chart, regions={"sample": (400, 300, 80, 80)})
ctx = aik.analyze("scene.jpg", cfg)
```

| Package | What it does |
|---|---|
| `aiimagekit.core` | exceptions (`AIImageKitError` tree), `LoadLimits`, `Verdict`, `Measurement` |
| `aiimagekit.io` | `load_image`: format allow-list, byte/dimension/pixel limits, decompression-bomb guard, EXIF orientation, ICC to sRGB |
| `aiimagekit.quality` | blur (re-blur score + direction), exposure, glare, noise; thresholds are parameters |
| `aiimagekit.geometry` | homographies, ArUco detection, plane pose, quadrilateral detection, rectification |
| `aiimagekit.color` | sRGB/Lab, CIEDE2000, chart-free illuminant estimation (grey-world, white-patch, shades-of-grey, grey-edge) and white balance (reference surface; von Kries / Bradford), optional chart correction, region colour, white reference |
| `aiimagekit.context` | `VisualContext`, `JSON_SCHEMA`, `validate_context` |
| `aiimagekit.evaluate` | run over a folder of real photos with optional human expectations |

## Development

```bash
uv venv --python 3.12 ~/.venvs/aiimagekit
VIRTUAL_ENV=~/.venvs/aiimagekit uv pip install -e ".[dev]"
python -m pytest          # synthetic oracles
~/.venvs/aiimagekit/bin/ruff check . && ~/.venvs/aiimagekit/bin/mypy
```

Evaluate your own photos with `aiimagekit.evaluate` or `tools/evaluate_folder.py` (results stay local; nothing is sent anywhere).

Docs: `docs/MVP_A_REPORT.md`, `docs/CAPABILITY_MATRIX.md`, `docs/limitations.md`,
`docs/DECISION_LOG.md`, `docs/PROVENANCE.md`, `docs/INTEGRATION.md`,
`docs/visual_context.schema.json`, `CHANGELOG.md`.

## Licence

Apache-2.0 (see `LICENSE`). Open source and general purpose.
