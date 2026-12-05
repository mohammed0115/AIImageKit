# Public API Design

| Field | Value |
|---|---|
| Status | **PROPOSED — NOT IMPLEMENTED** except names marked *(mvp-a)*, which exist on branch `mvp-a` @ `18c665e` |
| Principles | functions first, small facade second; explicit limits; no hidden I/O or downloads; results are frozen dataclasses (`CORE_IMAGE_CONTRACT.md`) |

## 1. Stability levels

| Level | Meaning | Marked by |
|---|---|---|
| stable | semver-protected from 1.0 | listed in `aiimagekit.__all__` and module `__all__` |
| provisional | may change in a minor release with a CHANGELOG entry | `aiimagekit.experimental.*` or docstring tag `Provisional:` |
| internal | no promise | leading underscore |

Before 1.0 everything is provisional; the list below is the intended 1.0 surface.

## 2. Import and package surface

```python
import aiimagekit as aik            # cheap: no cv2 model loads, no onnxruntime import
aik.__version__                     # from installed metadata (mvp-a has _version.py)
```
Top-level re-exports are lazy (PEP 562), as in AIDatasetKit.

## 3. Functions by group (intended 1.0 surface)

| Group | Functions / types | Wave |
|---|---|---|
| io | `load_image(source, limits=None, *, apply_exif_orientation=True, convert_to_srgb=True)` *(mvp-a)*, `sniff_format` *(mvp-a)*, `LoadLimits` *(mvp-a)*, `read_metadata(source, *, allow=..., allow_gps=False)`, `strip_metadata(src, dst)`, `save_image(img, dst, *, format, quality, strip=True)`, `iter_frames(source, limits)` | MVP-A / W1 |
| quality | `assess_quality` *(mvp-a)*, `assess_blur`, `assess_exposure`, `assess_glare`, `assess_noise` *(mvp-a)*; proposed: `assess_resolution`, `assess_compression` (JPEG blockiness), `assess_colour_cast`, `assess_document_legibility` | MVP-A / W2 |
| geometry | `fit_homography`, `detect_markers`, `estimate_plane_pose`, `detect_quad`, `rectify_plane`, `rectify_quad`, `local_scale` *(mvp-a)*; proposed: `deskew`, `undistort(camera_model)`, `calibrate_camera(board_views)` | MVP-A / W2 |
| color | `bgr_u8_to_lab`, `delta_e_2000`, `calibrate_from_image`, `measure_region`, `check_white_reference` *(mvp-a)*; proposed: `estimate_illuminant` (grey-world/white-patch/grey-edge), `dominant_colours`, `colourfulness` | MVP-A / W2 |
| texture | proposed: `texture_descriptors` (GLCM, LBP, Gabor energy), `texture_periodicity`, `grain_direction` | W2 |
| measure | proposed: `measure_distance(points, plane_pose)`, `measure_area(polygon, plane_pose)` → `PhysicalMeasurement` | W2 |
| hashing | proposed: `phash`, `dhash`, `hash_distance`, `near_duplicates(paths, threshold)` | W3 |
| privacy | proposed: `redact_regions(img, boxes, method="solid")`, `metadata_privacy_report` | W3 |
| datasets | proposed: `audit_image_folder(path, limits, checks=...) -> ImageDatasetAudit` | W3 |
| ocr | proposed: `read_text(img, engine="tesseract"\|"ppocr", languages=("ara","eng"))` → `OCRResult` | W5 (gated) |
| detect / segment | proposed: `detect_objects(img, model=...)`, `segment(img, prompts=..., model=...)` | W7 (gated) |
| embed / similarity | proposed: `embed_images(imgs, model=...)`, `SimilarityIndex.build/add/search/save/load` | W6 (gated) |
| context | `analyze(source, *, checks=..., limits=...) -> VisualContext` *(mvp-a)*, `VisualContext.to_json/summary` *(mvp-a)*, `validate_context` *(mvp-a)* | MVP-A |
| models | proposed: `ModelRegistry`, `list_models()`, `verify_model(path, model_id)`, `Runtime(providers=...)` | W4 |

## 4. Conventions

1. First positional argument is the image (array or `LoadedImage`) or the source; options are
   keyword-only.
2. Thresholds live in frozen `*Thresholds` dataclasses with documented defaults and their
   provenance (MVP-A pattern), never as magic numbers inside functions.
3. Any function that can be expensive accepts `limits=` and `deadline=`.
4. Model-backed functions require an explicit `model=` id registered in the local registry;
   there is no implicit "default model that downloads itself".
5. No function prints; logging via `logging.getLogger("aiimagekit")` with `NullHandler`.
6. Batch functions take iterables and yield results lazily (`Iterator[Result | ErrorRecord]`);
   one bad image yields an `ErrorRecord`, it does not abort the batch unless `fail_fast=True`.

## 5. CLI (proposal, W3)

`aiimagekit analyze PATH [--json] [--limits FILE]`, `aiimagekit audit-folder DIR`,
`aiimagekit models verify FILE --id ID`. The CLI is a thin wrapper; exit codes map error codes.

## 6. Example (illustrative of the intended API; only `analyze` exists today, on mvp-a)

```python
from aiimagekit import analyze
ctx = analyze("sample.jpg")                 # VisualContext, schema 1.x
if ctx.verdict == "fail":
    print(ctx.summary())                     # short, agent-friendly text
payload = ctx.to_dict()                      # JSON-safe, versioned
```
