# AIImageKit user guide

A practical, task-oriented guide for developers who are new to AIImageKit. Every Python
snippet in this guide runs as shown (Python 3.12, AIImageKit 0.1.0a1) on the small sample
images generated in [Sample images used in this guide](#sample-images-used-in-this-guide).

Contents

1. [What AIImageKit is, and is not](#1-what-aiimagekit-is-and-is-not)
2. [Install](#2-install)
3. [Quick start](#3-quick-start)
4. [Task recipes](#4-task-recipes)
   - [Sample images used in this guide](#sample-images-used-in-this-guide)
   - [4.1 Load images safely and set limits](#41-load-images-safely-and-set-limits)
   - [4.2 Check image quality and tune thresholds](#42-check-image-quality-and-tune-thresholds)
   - [4.3 Geometry: markers, plane pose, quads, rectification, pixels per mm](#43-geometry-markers-plane-pose-quads-rectification-pixels-per-mm)
   - [4.4 Colour](#44-colour)
   - [4.5 The VisualContext and its JSON schema](#45-the-visualcontext-and-its-json-schema)
   - [4.6 Evaluate a folder of your own photos](#46-evaluate-a-folder-of-your-own-photos)
   - [4.7 Enhancing images](#47-enhancing-images)
   - [4.8 Index a folder of images (dataset)](#48-index-a-folder-of-images-dataset)
   - [4.9 Check a dataset: decoding, near-duplicates, leakage, balance](#49-check-a-dataset-decoding-near-duplicates-leakage-balance)
   - [4.10 Image features as a table (records)](#410-image-features-as-a-table-records)
   - [4.11 Guidance: summary, caveats, next steps](#411-guidance-summary-caveats-next-steps)
   - [4.12 Capabilities for agents and tools](#412-capabilities-for-agents-and-tools)
5. [Deciding accept or retake](#5-deciding-accept-or-retake)
6. [Errors](#6-errors)
7. [Accuracy and limits in plain words](#7-accuracy-and-limits-in-plain-words)
8. [FAQ](#8-faq)

---

## 1. What AIImageKit is, and is not

AIImageKit is a general-purpose Python library (Apache-2.0) that turns one image into one
structured, versioned result. It does four things, plus optional
enhancement for display:

- **Safe loading**: a format allow-list, size and pixel limits checked before decoding, a
  decompression-bomb guard, EXIF orientation, ICC profile to sRGB, and metadata *presence*
  flags (for example "this file carries GPS"), never the metadata values.
- **Quality checks**: blur (with a motion direction hint), exposure, glare (specular
  highlights) and noise, each with a number, the limit it was judged against and a verdict.
- **Geometry**: ArUco marker detection, the pose of a flat plane from a known marker layout,
  dominant quadrilateral detection, perspective rectification, and image pixels per plane
  unit (for example pixels per millimetre).
- **Colour**: sRGB / CIELAB conversion, CIEDE2000, the colour of a region, a white-reference
  check, chart-free illuminant estimation and white balance, and optional colour-chart
  correction when you have a chart with known reference values.
- **Enhancement** (separate, explicit call): denoising and exposure correction for display or
  downstream use. Never part of `analyze()`, never measured on
  ([4.7](#47-enhancing-images)).

All of it is summarised by `aiimagekit.analyze()` in a `VisualContext`: verdicts, findings
with stable codes, and every measurement, serialisable to JSON for storage, logs or an AI
agent.

It is **not**:

- a business-rules engine. It reports what it measured; your application decides what that
  means (accept, retake, warn) and owns the user-facing messages;
- a trained ML model, an object detector, OCR or a face detector;
- a network service. It makes no network calls; your images never leave your process;
- an image editor or saver. Apart from a few deterministic enhancements
  ([4.7](#47-enhancing-images)) it does not change pixels; the only file it writes is a clean
  copy without metadata (`save_clean`, section 4.1);
- a colorimetric instrument without a chart. Chart-free colour is *relative* (it removes a
  colour cast), not absolute;
- validated on real photographs yet. Every number so far comes from synthetic images with
  known ground truth; default thresholds are provisional. See [section 7](#7-accuracy-and-limits-in-plain-words).

## 2. Install

AIImageKit is not on PyPI yet. Install it from GitHub, pinned to a commit:

```bash
pip install "aiimagekit @ git+https://github.com/mohammed0115/AIImageKit.git@dd684af4f43a2339dfc22c7cc461c2153ae223cb"
```

A release tag will follow; switch the pin from the commit SHA to the tag once it exists. pip
and uv need the `git` command for this kind of dependency: slim Docker images
(`python:3.12-slim`) lack it, so install `git` in the build stage (`docs/INTEGRATION.md`). In a
`pyproject.toml`:

```toml
dependencies = [
    "aiimagekit @ git+https://github.com/mohammed0115/AIImageKit.git@dd684af4f43a2339dfc22c7cc461c2153ae223cb",
]
```

Requirements and notes:

- **Python 3.11 to 3.13.**
- Dependencies: `numpy>=2,<3`, `pillow>=11,<14` and `opencv-python-headless>=4.12.0.88,<4.14`.
  The OpenCV 4.12 wheels themselves declare `numpy<2.3`; with OpenCV 4.13 (no numpy upper
  bound) any numpy 2.x works. CI tests both ends: OpenCV 4.12.0.88 + numpy 2.0 + Pillow 11,
  and the newest OpenCV 4.13 / numpy / Pillow (D-038).
- **OpenCV**: the library depends on `opencv-python-headless`. Do **not** install
  `opencv-python` (or `opencv-contrib-python`) in the same environment: the packages share
  the `cv2` module, overwrite each other's files and break in confusing ways. If your project
  already pins another OpenCV build, align on the headless one first.
- **HEIC / HEIF and AVIF are not supported** (common on iPhones). Convert to JPEG or PNG
  before calling the library (for example with the phone's "most compatible" camera setting,
  or a server-side converter). Accepted formats: JPEG, PNG, WebP, TIFF, BMP.
  `load_image` refuses HEIF and AVIF even when a decoder plugin is registered
  (`pillow_heif.register_heif_opener()`, or Pillow's own AVIF support), and
  `LoadLimits(allowed_formats=...)` cannot include them (D-041): those plugins handle EXIF
  orientation and colour themselves (pillow-heif rotates the pixels and does not convert
  nclx-only colour to sRGB), so the library could not vouch for orientation, colour or the
  metadata record. If you must accept them, decode them yourself, make the pixels upright
  and sRGB, and pass the uint8 BGR array to `aik.analyze(array)`.

Check the install:

```python
import aiimagekit as aik

print(aik.__version__, aik.SCHEMA_VERSION)  # 0.1.0a1 1.6.0
```

## 3. Quick start

```python
import cv2
import numpy as np

import aiimagekit as aik

# Any photo works; here we draw one so the snippet is self-contained.
rng = np.random.default_rng(7)
small = rng.integers(60, 200, (75, 100, 3), dtype=np.uint8)
img = cv2.resize(small, (800, 600), interpolation=cv2.INTER_NEAREST)
cv2.imwrite("quick.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])

ctx = aik.analyze("quick.jpg")  # a path, bytes, a binary stream or a uint8 BGR array

print(ctx.verdict)  # Verdict.PASS / FAIL / NOT_MEASURED (fail only on an error finding)
print(ctx.summary())  # one English line for logs: "Verdict pass: no problems found."

for f in ctx.findings:  # what is wrong, with stable codes
    print(f.code, f.severity.value, f.message)

d = ctx.to_dict()  # JSON-ready; this dict is the stable contract
blur = d["quality"]["blur"]
print(blur["verdict"], blur["score"]["value"], blur["score"]["limit"])
print(d["quality"]["exposure"]["mean_luma"], d["quality"]["noise"]["sigma"]["value"])
print(d["image"]["width"], d["image"]["height"], d["image"]["source"]["source_format"])
```

What you get back:

| Part | Meaning |
|---|---|
| `ctx.verdict` | `pass`, `fail` or `not_measured`: the worst verdict of the checks that ran (`fail` beats `not_measured` beats `pass`), where an advisory check (one whose failure is a `warning` finding: noise, white reference, chart-free white balance) never makes it `fail`. So `fail` implies at least one `error` finding; `pass` can still carry `warning` findings |
| `ctx.findings` | tuple of `Finding(code, severity, message)`; codes are stable, messages are English diagnostics (not UI text) |
| `d["quality"]` | `blur`, `exposure`, `glare`, `noise`, each with its own `verdict` and measurements `{name, value, limit, comparison, unit, verdict}`; `failing` lists every check that did not pass, `warnings` the advisory ones among them (they do not fail `quality.verdict`) |
| `d["geometry"]` | markers, plane pose and quad, when requested |
| `d["color"]` | white reference, white balance, chart calibration and region colours, when requested; `accuracy` says `chart`, `relative` or `uncorrected`; `warnings` lists `white_reference` / `white_balance` when their own verdict is `fail` (advisory) |
| `d["image"]` | size and a record of loading (format, orientation, ICC, frames, metadata presence, warnings) |

Do not decide on `ctx.verdict` alone; read [section 5](#5-deciding-accept-or-retake).

## 4. Task recipes

### Sample images used in this guide

Run this once in an empty folder. It draws every image the recipes below use: a textured
scene, blurred / dark / glare / noisy variants, a board with four ArUco markers seen in
perspective, a scene under warm light with a sheet of white paper, a JPEG with a GPS block
and a 5-page TIFF.

```python
# make_samples.py
import cv2
import numpy as np
from PIL import Image

from aiimagekit.color import srgb_decode_u8, srgb_encode
from aiimagekit.geometry import render_marker

rng = np.random.default_rng(7)


def textured_scene(h: int = 600, w: int = 800) -> np.ndarray:
    small = rng.integers(60, 200, (h // 8, w // 8, 3), dtype=np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    for _ in range(40):
        centre = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        colour = tuple(int(c) for c in rng.integers(30, 220, 3))
        cv2.circle(img, centre, int(rng.integers(5, 40)), colour, -1, cv2.LINE_AA)
    return img


scene = textured_scene()
cv2.imwrite("scene.jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite("blurred.jpg", cv2.GaussianBlur(scene, (0, 0), 3))
cv2.imwrite("dark.jpg", (scene * 0.2).astype(np.uint8))
glare = scene.copy()
cv2.circle(glare, (400, 300), 60, (255, 255, 255), -1)
cv2.imwrite("glare.jpg", glare)
noisy = np.clip(scene + rng.normal(0, 12, scene.shape), 0, 255).astype(np.uint8)
cv2.imwrite("noisy.png", noisy)

# A flat board, 240 x 180 mm, with 30 mm markers (ids 0-3) centred 25 mm from each corner,
# drawn at 4 px/mm and then seen in perspective.
PX = 4
board = np.full((180 * PX, 240 * PX, 3), 235, np.uint8)
centres = {0: (25, 25), 1: (215, 25), 2: (215, 155), 3: (25, 155)}
for marker_id, (cx, cy) in centres.items():
    x0, y0 = (cx - 15) * PX, (cy - 15) * PX
    board[y0 : y0 + 30 * PX, x0 : x0 + 30 * PX] = render_marker(marker_id, 30 * PX)[:, :, None]
board[80 * PX : 100 * PX, 110 * PX : 130 * PX] = (40, 90, 200)  # a 20 mm colour sample
flat_corners = np.float32([[0, 0], [240 * PX, 0], [240 * PX, 180 * PX], [0, 180 * PX]])
photo_corners = np.float32([[120, 90], [880, 140], [840, 700], [160, 660]])
warp = cv2.getPerspectiveTransform(flat_corners, photo_corners)
cv2.imwrite("board.png", cv2.warpPerspective(board, warp, (1000, 800), borderValue=(60, 60, 60)))

# The textured scene with white paper (x 40-200, y 40-160) and a uniform sample patch
# (x 400-480, y 300-380), lit by a warm light: linear R, G, B scaled by 1.0, 0.85, 0.6.
warm = scene.copy()
warm[40:160, 40:200] = 240
warm[300:380, 400:480] = (90, 140, 160)
linear = srgb_decode_u8(warm[..., ::-1]) * np.array([1.0, 0.85, 0.6])
warm = np.round(srgb_encode(np.clip(linear, 0, 1))[..., ::-1] * 255).astype(np.uint8)
cv2.imwrite("warm.png", warm)

# A JPEG carrying a camera model and a GPS block (fake values).
exif = Image.Exif()
exif[0x0110] = "Example camera"
gps = exif.get_ifd(0x8825)
gps[1], gps[2] = "N", (1.0, 2.0, 3.0)
Image.fromarray(scene[:, :, ::-1]).save("gps.jpg", exif=exif)

# A 5-page TIFF.
pages = [Image.new("RGB", (64, 64), (i * 40, 80, 120)) for i in range(5)]
pages[0].save("pages.tif", save_all=True, append_images=pages[1:])
print("samples written")
```

Images from OpenCV are **BGR**, `uint8`. Every function that takes an array expects that
(grey `H x W` is accepted too); `LoadedImage.rgb` gives you an RGB copy when you need one.

### 4.1 Load images safely and set limits

`aik.load_image()` (and `aik.analyze()`, which calls it) never hands untrusted bytes to a
decoder before checking them: the format is sniffed from magic bytes and must be on the
allow-list, then the byte size, width, height, pixel count and frame count are checked from
the header, and again after decoding.

```python
import aiimagekit as aik

limits = aik.LoadLimits(
    max_bytes=25 * 1024 * 1024,  # file size
    max_width=8000,
    max_height=8000,
    max_pixels=40_000_000,  # also the decompression-bomb guard
    max_frames=8,  # multi-page TIFF, animated WebP/PNG: more frames are refused
    allowed_formats=frozenset({"JPEG", "PNG", "WEBP"}),
)

img = aik.load_image("scene.jpg", limits)
print(img.bgr.shape, img.bgr.dtype)  # (600, 800, 3) uint8, always BGR
print(img.source_format, img.size, img.exif_orientation, img.orientation_applied)
print(img.icc_profile_present, img.converted_to_srgb, img.warnings)

# Bytes and binary streams work the same way (for example an uploaded file object).
with open("scene.jpg", "rb") as fh:
    print(aik.load_image(fh, limits).size)
data = open("scene.jpg", "rb").read()
print(aik.load_image(data, limits).size)

# Reuse the limits in analyze().
ctx = aik.analyze("scene.jpg", aik.AnalysisConfig(limits=limits))
print(ctx.to_dict()["image"]["source"]["source_format"])
```

Defaults (`aik.LoadLimits()`): 64 MiB, 12 000 x 12 000 px, 50 MP, 64 frames, formats JPEG,
PNG, WEBP, TIFF, BMP. Load options: `apply_exif_orientation=True` (rotate to upright) and
`convert_to_srgb=True` (apply an embedded ICC profile).

**Multi-frame files.** Only the first frame is decoded and analysed. `n_frames` reports the
count; a file with more than `max_frames` frames is refused before any frame is decoded:

```python
import aiimagekit as aik

tif = aik.load_image("pages.tif")
print(tif.n_frames, tif.frame_index)  # 5 0  (frame 0 is the one analysed)

try:
    aik.load_image("pages.tif", aik.LoadLimits(max_frames=3))
except aik.ImageTooLargeError as exc:
    print(exc.code, exc.limit_name, exc.limit_value)  # limit.image_too_large max_frames 3
```

**Metadata and GPS presence.** The loader reports which *kinds* of metadata a file carries.
It never reads coordinates, serial numbers or names into any output.

```python
import aiimagekit as aik
from aiimagekit.io import IDENTIFYING_METADATA, METADATA_KINDS

img = aik.load_image("gps.jpg")
print(sorted(img.metadata_present))  # ['device', 'exif', 'gps']
print(img.gps_present)  # True
print(sorted(img.identifying_metadata))  # ['gps']  (kinds that can identify a person/place/device)
print(sorted(IDENTIFYING_METADATA))
print(len(METADATA_KINDS), "kinds can be reported")

ctx = aik.analyze("gps.jpg")
print([f.code for f in ctx.findings if f.code.startswith("input.")])
# ['input.identifying_metadata']  (severity info)
```

**Clean copies without metadata.** `aik.save_clean(source, dest)` writes a copy that keeps
only the pixels and the colour profile: the file is loaded with the same limits as
`load_image`, the EXIF orientation is applied to the pixels (the copy is upright and has no
orientation tag), an RGB ICC profile is embedded unchanged with the unconverted pixels, and
nothing else is written: no EXIF (so no GPS, device, date, owner, serial number or maker
notes), no XMP, IPTC, comments or PNG text, which covers every kind in
`IDENTIFYING_METADATA`. `aik.strip_metadata(source)` returns the same copy as bytes.

```python
import aiimagekit as aik

rec = aik.save_clean("gps.jpg", "gps_clean.jpg")  # format from the suffix, else the source's
print(rec.format, rec.size, sorted(rec.removed))  # JPEG (800, 600) ['device', 'exif', 'gps']
print(aik.load_image("gps_clean.jpg").metadata_present)  # frozenset()

clean_bytes = aik.strip_metadata(open("gps.jpg", "rb").read(), format="PNG")
```

Formats: JPEG (`quality`, default 95), PNG, WebP (lossless) and TIFF. Like `load_image`, the
copy is 8-bit RGB with alpha dropped and only the first frame. `keep_icc=False` converts the
pixels to sRGB and embeds no profile; a non-RGB profile (CMYK, gray) is always converted.
A JPEG copy is re-encoded (one more generation of compression); use PNG for a lossless copy.

### 4.2 Check image quality and tune thresholds

`aik.analyze()` always runs the four quality checks. To run only them, use
`aik.assess_quality()` on a BGR array:

```python
import cv2

import aiimagekit as aik

for name in ["scene.jpg", "blurred.jpg", "dark.jpg", "glare.jpg", "noisy.png"]:
    q = aik.assess_quality(cv2.imread(name))
    print(f"{name:12} {q.verdict.value:5} failing={q.failing()} warnings={q.warnings()}")
    print(
        f"  blur score {q.blur.score.value:.2f} (limit {q.blur.score.limit}),"
        f" mean luma {q.exposure.mean_luma:.0f} status {q.exposure.status.value},"
        f" glare {100 * q.glare.fraction.value:.2f}% in {q.glare.n_regions} region(s),"
        f" noise sigma {q.noise.sigma.value:.1f}"
    )
```

What each check measures (all on a copy shrunk to `analysis_side` = 1024 px long side,
except noise, which uses a full-resolution centre crop):

| Check | Measurement | Default limit | Fails when |
|---|---|---|---|
| blur | re-blur score, 0 = sharp, 1 = blurred; `worst_direction_deg` and `anisotropy` hint at motion | `max_blur_score` 0.5 | score > 0.5; a flat image (no structure) is `not_measured` |
| exposure | mean luma; fraction of crushed shadows (all channels <= 5) and clipped highlights (any channel >= 250) | mean 50..205, shadows <= 5 %, highlights <= 2 % | any of the four; `status` is `ok`, `under`, `over` or `under_and_over` |
| glare | area fraction of bright, colourless pixels (max channel >= 240, saturation <= 0.12) in blobs >= 4 px that contain a near-clipped core (a pixel >= 250); optionally only inside `glare_region` | `max_fraction` 0.01 (1 %) | fraction > 1 % |
| noise | Immerkaer noise sigma in grey levels | `max_noise_sigma` 6.0 | sigma > 6 |

**Tuning.** All limits are parameters. Pass a `QualityThresholds` (directly, or inside an
`AnalysisConfig`):

```python
import aiimagekit as aik
from aiimagekit.quality import ExposureThresholds, GlareThresholds

strict = aik.QualityThresholds(
    max_blur_score=0.4,  # stricter on blur
    max_noise_sigma=8.0,  # more tolerant of noise
    exposure=ExposureThresholds(min_mean_luma=60, max_highlight_fraction=0.01),
    glare=GlareThresholds(min_value=250, max_fraction=0.02),  # white subject: raise min_value
)
cfg = aik.AnalysisConfig(quality=strict)
for name in ["scene.jpg", "noisy.png", "glare.jpg"]:
    print(name, aik.analyze(name, cfg).summary())
```

Valid ranges are checked when the thresholds are built (`InvalidParameterError`):
`max_blur_score` in (0, 1], where **1.0 turns the blur verdict off** (the score never exceeds
1; a flat image is still `not_measured`); `max_noise_sigma` finite and > 0 (use 1000 to turn
the noise verdict off: the estimate of 8-bit data cannot exceed about 426);
`blur_reblur_sigma` in [0.5, 5]; `analysis_side` and `noise_crop` >= 64.

**White or light-grey subjects and glare.** Glare is "bright, colourless and clipped
somewhere": a bright region is glare only if it contains a pixel at or above
`GlareThresholds.min_core_value` (default 250). A correctly exposed light, matte subject
therefore passes. When the subject itself is clipped, or you want glare judged only where it
matters, limit the check with `glare_region` (a boolean mask or `(x, y, width, height)` in
image pixels; the fraction is then relative to the region):

```python
import numpy as np

import aiimagekit as aik
from aiimagekit.quality import GlareThresholds

img = aik.load_image("scene.jpg").bgr
h, w = img.shape[:2]

# 1) Only judge glare on the surface of interest (here the middle of the frame).
cfg = aik.AnalysisConfig(glare_region=(w // 4, h // 4, w // 2, h // 2))
ctx = aik.analyze(img, cfg)
print(ctx.to_dict()["quality"]["glare"]["region"])  # True

# 2) Judge glare everywhere except a white subject you have a mask for.
subject = np.zeros((h, w), bool)
subject[100:300, 200:500] = True
ctx = aik.analyze(img, aik.AnalysisConfig(glare_region=~subject))

# 3) Or only count clipped pixels at all (stricter than the core rule).
strict_glare = aik.QualityThresholds(glare=GlareThresholds(min_value=249))
ctx = aik.analyze(img, aik.AnalysisConfig(quality=strict_glare))

# 4) Leave out a region explicitly. The white reference and detected markers (with their
#    white quiet zone) are left out automatically (exclude_known_from_glare=True).
ctx = aik.analyze(img, aik.AnalysisConfig(glare_exclude=(0, 0, 120, 80)))

# The rule before D-039 (every bright colourless pixel) is still available:
legacy = GlareThresholds(min_core_value=None)
```

The individual checks are available too, for example on a crop:

```python
import cv2

from aiimagekit.core import to_gray
from aiimagekit.quality import assess_blur, assess_exposure, assess_glare, assess_noise

img = cv2.imread("blurred.jpg")
crop = img[100:400, 200:600]
blur = assess_blur(to_gray(crop), max_score=0.5)
print(blur.verdict.value, round(blur.score.value, 3), blur.worst_direction_deg, blur.anisotropy)
print(assess_exposure(crop).status.value)
print(assess_glare(crop).fraction.value)
print(assess_noise(to_gray(crop), max_sigma=6.0).sigma.value)
```

**Plain or smooth subjects.** Smooth shading pushes the blur score up even when the photo
is sharp, because there is no fine detail to judge. Measure blur where sharp content is
(D-044):

```python
import aiimagekit as aik

# On the markers (needs marker_layout), or on a region you choose.
cfg = aik.AnalysisConfig(blur_on_markers=True)  # add marker_layout=... for your layout
cfg = aik.AnalysisConfig(blur_region=(100, 100, 400, 300))
# Or report "not measured" when there is too little texture (opt-in; heavy blur is then
# not_measured too, never pass).
cfg = aik.AnalysisConfig(quality=aik.QualityThresholds(blur_min_detail_fraction=0.01))
```

Motion blur (D-048): `quality.blur.motion_likely` and the warning `quality.motion_blur` need a
failing, directional blur that still has some detail along the blurred direction; blurred
line textures (no detail along the lines) are not called motion. Per-direction scores are in
`quality.blur.directions`.
Motion blur: when the blur check fails and the blur is strongly directional (anisotropy
> 0.15), `analyze` adds `quality.motion_blur` with the direction (0, 45, 90 or 135 degrees).

### 4.3 Geometry: markers, plane pose, quads, rectification, pixels per mm

**ArUco markers and plane pose.** Describe where each marker sits on your flat plane, in any
unit you like (millimetres below); `estimate_plane_pose` fits the plane-to-image homography
from every detected corner.

```python
import cv2
import numpy as np

import aiimagekit as aik
from aiimagekit.geometry import apply_homography, detect_markers, estimate_plane_pose, local_scale

layout = aik.MarkerLayout.from_centres(
    {0: (25, 25), 1: (215, 25), 2: (215, 155), 3: (25, 155)},  # marker centres, mm
    side=30,  # marker side, mm (black square, without the white quiet zone)
    dictionary="4X4_50",  # also 4X4_100, 5X5_100, 6X6_250, ARUCO_ORIGINAL
)
img = cv2.imread("board.png")
found = detect_markers(img, layout.dictionary)
print([m.marker_id for m in found])  # [0, 1, 2, 3]

pose = estimate_plane_pose(found, layout, min_markers=2)
assert pose is not None, "too few markers"
print(f"rms {pose.rms_px:.2f} px, max {pose.max_px:.2f} px, markers {pose.marker_ids}")

# Pixels per millimetre at a point on the board (it changes across a tilted plane).
print(local_scale(pose.plane_to_image, [[120, 90], [25, 25], [215, 155]]))

# Map between plane (mm) and image (px).
print(apply_homography(pose.plane_to_image, [[120, 90]]))  # board centre in the image
image_to_plane = np.linalg.inv(pose.plane_to_image)
a, b = apply_homography(image_to_plane, [[300, 300], [700, 320]])
print(f"distance between the two image points on the board: {np.linalg.norm(a - b):.1f} mm")
```

To print your own markers, `render_marker(marker_id, side_px)` returns the bitmap; leave a
white margin around each marker. Arrange at least three markers spread over the plane: with
two on one side, far parts of the plane are extrapolated (`geometry.pose_extrapolated`).

**Rectification** (fronto-parallel view of part of the plane, at a resolution you choose):

```python
import cv2

import aiimagekit as aik
from aiimagekit.geometry import detect_markers, estimate_plane_pose, rectify_plane

layout = aik.MarkerLayout.from_centres(
    {0: (25, 25), 1: (215, 25), 2: (215, 155), 3: (25, 155)}, side=30
)
img = cv2.imread("board.png")
pose = estimate_plane_pose(detect_markers(img), layout)
# region = (x0, y0, x1, y1) in plane units; 5 px per mm -> 1200 x 900 px output
flat = rectify_plane(img, pose.plane_to_image, (0, 0, 240, 180), px_per_unit=5)
print(flat.shape)  # (900, 1200, 3)
sample = flat[80 * 5 : 100 * 5, 110 * 5 : 130 * 5]  # the 20 mm patch at (110..130, 80..100) mm
print(sample.reshape(-1, 3).mean(axis=0).round())  # BGR close to (40, 90, 200)
cv2.imwrite("board_flat.png", flat)
```

**Quadrilateral detection without markers** (one dominant object contrasting with its
background, fully inside the frame):

```python
import cv2

from aiimagekit.geometry import detect_quad, rectify_quad

img = cv2.imread("board.png")
quad = detect_quad(img, min_area_fraction=0.05)
if quad is None:
    print("no quadrilateral found")
else:
    print(quad.corners.round(1))  # TL, TR, BR, BL in image px
    print(round(quad.area_fraction, 3), quad.refined)
    # Without markers the real size is unknown: choose the output size (here 4:3).
    flat = rectify_quad(img, quad.corners, width=960, height=720)
    print(flat.shape)
```

**The same in `analyze()`**:

```python
import aiimagekit as aik

layout = aik.MarkerLayout.from_centres(
    {0: (25, 25), 1: (215, 25), 2: (215, 155), 3: (25, 155)}, side=30
)
ctx = aik.analyze("board.png", aik.AnalysisConfig(marker_layout=layout, detect_quad=True))
geo = ctx.to_dict()["geometry"]
print(geo["verdict"], geo["requested"])
pp = geo["plane_pose"]
print(pp["marker_ids"], pp["reprojection_rms_px"], pp["px_per_unit_at_image_centre"])
print(geo["quad"]["corners"])

# A photo without the markers: not_measured plus an ERROR finding.
miss = aik.analyze("scene.jpg", aik.AnalysisConfig(marker_layout=layout))
print(miss.to_dict()["geometry"]["verdict"], [f.code for f in miss.findings])
```

A `reprojection_rms_px` above about 1 px suggests bad detections or lens distortion (there is
no lens-distortion model).

**Regions in plane coordinates.** When the markers give a plane pose, regions can be
given in the layout's units instead of pixels; they follow the plane from photo to photo
(D-047):

```python
from aiimagekit.geometry import PlaneRegion

cfg = aik.AnalysisConfig(
    marker_layout=layout,
    white_reference=PlaneRegion.rect(60, 70, 40, 30),  # mm on the plane
    regions={"sample": PlaneRegion.rect(120, 70, 50, 40)},
)
```

Without a pose these regions are not measured (`null` in `color.regions`) and the warning
`geometry.region_unmapped` names them.

**Detector parameters.** `detect_markers(image, dictionary, settings)` and
`AnalysisConfig(marker_detector=...)` take a `MarkerDetectorSettings` (D-045). The library's
default `min_marker_distance_rate` is 0.08 (OpenCV's own default 0.125 drops some markers on
OpenCV 4.12 and 4.13). Any other OpenCV detector parameter goes through `extra`:

```python
from aiimagekit.geometry import MarkerDetectorSettings

settings = MarkerDetectorSettings(extra={"adaptiveThreshConstant": 10})
cfg = aik.AnalysisConfig(marker_layout=layout, marker_detector=settings)
```

Check a change on your own photos: on synthetic scenes a constant of 10 found fewer small
markers than the default 7.

### 4.4 Colour

#### sRGB, Lab and CIEDE2000

```python
import numpy as np

import aiimagekit as aik
from aiimagekit.color import bgr_u8_to_lab, delta_e_76, lab_to_bgr_u8, lab_to_hex

bgr = np.array([[40, 90, 200], [44, 92, 196]], dtype=np.uint8)  # two similar oranges, BGR
lab = bgr_u8_to_lab(bgr)  # D65 CIELAB, assumes sRGB input
print(lab.round(2))
print(float(aik.delta_e_2000(lab[0], lab[1])))  # CIEDE2000; < 1 is barely visible
print(float(delta_e_76(lab[0], lab[1])))
print(lab_to_hex(lab[0]), lab_to_bgr_u8(lab[0]))  # '#C85A28' [ 40  90 200]

# delta_e_2000 broadcasts over (..., 3) arrays: compare many colours at once.
refs = np.array([[50.0, 0, 0], [60, 20, -10]])
print(aik.delta_e_2000(lab[0], refs))
```

#### Colour of a region, and a white-reference check

A region is `(x, y, width, height)` in image pixels, or a boolean mask of the image's shape.
Means are taken in linear light, then converted to Lab.

```python
import cv2

from aiimagekit.color import check_white_reference, measure_region

img = cv2.imread("warm.png")
patch = measure_region(img, (410, 310, 60, 60))
print(patch.mean_lab.round(2), patch.hex, patch.n_pixels, patch.clipped_fraction)

paper = check_white_reference(img, (50, 50, 140, 100))  # the white sheet
print(paper.verdict.value)  # fail: the warm light gives the paper a yellow cast
for m in (paper.chroma, paper.lightness_min, paper.lightness_max, paper.uniformity):
    print(m.name, round(m.value, 2), m.verdict.value)
```

The white-reference check judges the *capture* (cast C*, lightness L*, uneven light across
the sheet), not the true colour of the surface.

#### Chart-free white balance and illuminant estimation

No chart is needed. Either mark a neutral surface (white or grey paper, a grey card, a plain
wall) as the reference, or let a statistical method estimate the light from the scene.

```python
import cv2

import aiimagekit as aik
from aiimagekit.color import estimate_all, measure_region, method_spread_deg

img = cv2.imread("warm.png")

# 1) From a neutral reference surface (preferred when you have one).
res = aik.white_balance(img, reference_region=(50, 50, 140, 100))
print(res.applied, res.verdict.value, res.source)  # True pass reference_surface
print("cast before", res.cast_before.to_dict())  # C* ~18: yellowish
print("cast after ", res.cast_after.to_dict())  # C* ~0
print("gains R,G,B", res.gains.round(3))
cv2.imwrite("warm_balanced.png", res.image)  # same dtype and BGR order as the input
print(measure_region(res.image, (410, 310, 60, 60)).hex)

# 2) Without a reference: estimate the light (grey_world, white_patch, shades_of_grey, grey_edge).
est = aik.estimate_illuminant(img, method="shades_of_grey")
print(est.verdict.value, est.reliable, est.illuminant.round(3), est.warnings)
res2 = aik.white_balance(img, method="grey_edge", adaptation="bradford")
print(res2.applied, res2.verdict.value)  # not applied (image None) if the estimate is unreliable

# Methods that disagree mean the scene breaks at least one method's assumption.
spread = method_spread_deg(list(estimate_all(img).values()))
print(f"method spread {spread:.2f} deg")
print(res.accuracy)  # every chart-free result says it is relative
```

`white_balance` also accepts `uint16` images and returns the same dtype. `adaptation` is
`von_kries` (per-channel gains, the default) or `bradford` (chromatic adaptation to D65).

In `analyze()`, add a `WhiteBalanceSettings`; with `apply_to_regions=True` the colour of your
regions is reported after white balance:

```python
import aiimagekit as aik

ws = aik.WhiteBalanceSettings(reference_region=(50, 50, 140, 100), apply_to_regions=True)
cfg = aik.AnalysisConfig(
    white_balance=ws,
    white_reference=(50, 50, 140, 100),
    regions={"sample": (410, 310, 60, 60)},
)
ctx = aik.analyze("warm.png", cfg)
color = ctx.to_dict()["color"]
print(color["accuracy"])  # relative
wb = color["white_balance"]
print(wb["applied"], wb["cast_before"], wb["method_spread_deg"])
print(color["regions"]["sample"]["hex"], color["regions"]["sample"]["white_balanced"])
print([(f.code, f.severity.value) for f in ctx.findings])
# [('color.white_reference_failed', 'warning'), ('color.cast_estimated', 'info')]

# Estimate path (no reference): the section becomes not_measured and a
# color.white_balance_unreliable warning is added when the methods disagree by more
# than max_method_spread_deg (default 5 degrees).
est_only = aik.analyze("warm.png", aik.AnalysisConfig(white_balance=aik.WhiteBalanceSettings()))
print(est_only.to_dict()["color"]["white_balance"]["source"])  # grey_world
```

#### Optional: colour-chart correction (absolute colour)

Only if you have a physical chart **and its reference Lab values** (from the vendor's
datasheet or a spectrophotometer; AIImageKit ships no vendor chart data). The chart must be
on the same plane as a marker layout, in the same units, so its patches can be located.

```python
import cv2
import numpy as np

import aiimagekit as aik
from aiimagekit.color import lab_to_bgr_u8, srgb_decode_u8, srgb_encode
from aiimagekit.geometry import render_marker

# Reference Lab values of a 12-patch chart (made-up values for this example).
labs = [
    (30, 20, -30), (40, -20, 20), (50, 40, 30), (60, -30, -20), (70, 10, 60), (45, 0, 0),
    (80, -5, 5), (35, 30, 10), (55, -40, 40), (65, 20, -40), (25, 0, -25), (90, 0, 2),
]  # fmt: skip
chart = aik.ColorChart.grid("my-chart", labs, cols=6, patch_size=20, gap=4, origin=(50, 44))
centres = {0: (25, 25), 1: (215, 25), 2: (215, 155), 3: (25, 155)}
layout = aik.MarkerLayout.from_centres(centres, side=30)

# Draw the board with markers and chart, distort its colours, view it in perspective.
PX = 4
board = np.full((180 * PX, 240 * PX, 3), 235, np.uint8)
for marker_id, (cx, cy) in centres.items():
    x0, y0 = (cx - 15) * PX, (cy - 15) * PX
    board[y0 : y0 + 120, x0 : x0 + 120] = render_marker(marker_id, 120)[:, :, None]
for p in chart.patches:
    (cx, cy), h = p.center, p.size / 2
    board[int((cy - h) * PX) : int((cy + h) * PX), int((cx - h) * PX) : int((cx + h) * PX)] = (
        lab_to_bgr_u8(p.lab)
    )
mix = np.array([[0.9, 0.05, 0], [0.05, 0.8, 0.05], [0, 0.1, 0.7]])  # camera colour error
linear = srgb_decode_u8(board[..., ::-1]) @ mix.T
board = np.round(srgb_encode(np.clip(linear, 0, 1))[..., ::-1] * 255).astype(np.uint8)
warp = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [960, 0], [960, 720], [0, 720]]),
    np.float32([[120, 90], [880, 140], [840, 700], [160, 660]]),
)
cv2.imwrite("chart_scene.png", cv2.warpPerspective(board, warp, (1000, 800)))

cfg = aik.AnalysisConfig(
    marker_layout=layout,
    chart=chart,
    correction_model=aik.CorrectionModel.MATRIX,  # or DIAGONAL, AFFINE
    regions={"patch": (480, 380, 20, 20)},
)
ctx = aik.analyze("chart_scene.png", cfg)
color = ctx.to_dict()["color"]
print(color["verdict"], color["accuracy"])  # pass chart
de = color["calibration"]["delta_e2000"]
print("before", de["before"]["mean"], "after", de["after"]["mean"], "loo", de["leave_one_out"])
print(color["regions"]["patch"]["chart_corrected"])  # True
```

Calibration fails (`color.calibration_failed`) when the mean CIEDE2000 after correction is
above 3 or the maximum above 6 (`CalibrationThresholds`). Low-level functions:
`aiimagekit.color.sample_chart`, `calibrate`, `calibrate_from_image`.

### 4.5 The VisualContext and its JSON schema

`ctx.to_dict()` is the stable contract (schema id `aiimagekit.visual_context`, version
`1.6.0`; 1.6 added the `guidance` block, see [4.11](#411-guidance-summary-caveats-next-steps));
within major version 1, changes are additive. `ctx.to_json()` gives deterministic
JSON (sorted keys).

```python
import json

import aiimagekit as aik
from aiimagekit.context import FINDING_CODES, JSON_SCHEMA, SCHEMA_ID

ctx = aik.analyze("blurred.jpg")
text = ctx.to_json(indent=1)  # store this
stored = json.loads(text)

print(stored["schema"], stored["schema_version"], stored["library_version"])
print(sorted(stored))  # top-level keys
print(aik.validate_context(stored))  # [] means structurally valid

# When reading stored results back, check the schema before trusting the fields.
assert stored["schema"] == SCHEMA_ID and stored["schema_version"].split(".")[0] == "1"

# The validator also catches unknown codes and missing sections.
broken = dict(stored, findings=[{"code": "quality.typo", "severity": "error", "message": ""}])
print(aik.validate_context(broken))

print(JSON_SCHEMA["$id"], len(FINDING_CODES), "finding codes")
```

`validate_context` is structural (required keys, enums, finding codes), not a full JSON
Schema validator. The full schema is in `docs/visual_context.schema.json` (identical to
`aiimagekit.context.JSON_SCHEMA`); use a JSON Schema validator of your choice with it if you
need stricter checks.

For an AI agent, `ctx.summary()` is a compact English paragraph, and `ctx.to_dict()` gives the
full evidence; give the agent the finding codes and their meanings from `FINDING_CODES`.

### 4.6 Evaluate a folder of your own photos

Default thresholds are provisional. Before you rely on them, run the library over a folder
of your own photos and compare its answers with what a person expects. Everything stays on
your machine.

For an image `name.jpg`, an optional sidecar `name.expect.json` maps dotted paths of the
context dict to the expected value:

```json
{"verdict": "fail", "quality.blur.verdict": "fail", "quality.exposure.status": "ok"}
```

```python
import json
import shutil
from pathlib import Path

import aiimagekit as aik
from aiimagekit.evaluate import evaluate_folder

photos = Path("photos")
photos.mkdir(exist_ok=True)
for name in ["scene.jpg", "blurred.jpg", "dark.jpg"]:
    shutil.copy(name, photos / name)
(photos / "blurred.expect.json").write_text(
    json.dumps({"verdict": "fail", "quality.blur.verdict": "fail"})
)
(photos / "dark.expect.json").write_text(
    json.dumps({"quality.exposure.status": "under", "quality.noise.verdict": "pass"})
)

# Your own configuration: the thresholds you intend to use in production.
config = aik.AnalysisConfig(
    quality=aik.QualityThresholds(max_blur_score=0.45, max_noise_sigma=7.0),
    limits=aik.LoadLimits(max_pixels=40_000_000),
)
results = evaluate_folder(photos, out=Path("eval_out"), config=config)
for r in results:
    verdict = r.error or r.context["verdict"]
    mismatches = [(path, want, got) for path, want, got, ok in r.checks if not ok]
    print(f"{r.name:12} {verdict:5} expectations ok={r.ok} {mismatches}")

summary = json.loads(Path("eval_out/summary.json").read_text())
print(summary["n_images"], summary["n_expectations_failed"], summary["verdicts"])
```

Output: one `eval_out/<image>.json` per image (`context`, `error`, `checks`) and
`eval_out/summary.json`. Files that fail to load are recorded with their error instead of
stopping the run. Paths can index lists, for example `"findings.0.code"`.

From a source checkout there is also a command-line tool (default configuration; exit code 1
if any image errors or misses an expectation):

```bash
python tools/evaluate_folder.py photos --out eval_out
```

Use the results to choose thresholds per use case: collect photos people consider
acceptable and unacceptable, look at the measured values (`quality.blur.score.value`,
`quality.noise.sigma.value`, ...), and set limits between the two groups.

### 4.7 Enhancing images

`aiimagekit.enhance` makes an image nicer to *look at* or easier for a downstream step:
denoising, exposure correction, and a small pipeline. It is a separate, explicit call:
`analyze()` never enhances.

> **Measure on the original, show the enhanced.** Enhancement changes exactly the values the
> library measures: colour (Lab, white reference, region colour), exposure and noise. A
> denoiser also smooths fine detail and can make a blurred photo look, and score, sharper.
> Run `analyze()` / `assess_quality()` / `measure_region()` on the **original** image and
> keep its verdicts; use the enhanced image only for display or for steps that do not judge
> the capture. Every result repeats this in `result.note`.

Every function takes a `uint8` BGR (or grey) image, returns an `EnhanceResult` with a **new**
image (the input is never modified), the parameters used, and before / after measurements
made with the library's own noise and exposure code. Same input, same options: byte-identical
output.

**Denoise.** Methods `nl_means` (default; non-local means, edge-preserving), `bilateral`
(edge-preserving) and `gaussian` (blurs edges too). `strength` is `h` in grey levels for
`nl_means`, the colour sigma for `bilateral` and the spatial sigma in pixels for `gaussian`;
left out, it is derived from the measured noise (`nl_means`: `h` = noise sigma clamped to
3-20; `bilateral`: 3 x sigma clamped to 10-75; `gaussian`: 1 px).

```python
import cv2

from aiimagekit.enhance import denoise

noisy = cv2.imread("noisy.png")
result = denoise(noisy)  # nl_means, strength from the measured noise
print(result.steps[0].method, result.params["denoise"]["h"])  # nl_means 8.21...
before, after = result.before.noise_sigma, result.after.noise_sigma
print(f"noise sigma {before:.1f} -> {after:.1f}")  # 8.2 -> 1.8
cv2.imwrite("noisy_denoised.png", result.image)

strong = denoise(noisy, method="bilateral", strength=40)
print(strong.params["denoise"])  # sigma_color 40, sigma_space 3
```

**Correct exposure.** Methods `gamma_auto` (default: one gamma curve so the mean luma lands
on `target_mean`, default 118, the sRGB value of an 18 % grey; images already within
`tolerance` = 20 levels are left alone), `clahe` (adaptive histogram equalisation of the
L* channel only: `clip_limit` 2.0, `tile_grid` 8) and `stretch` (luma percentiles
`low_percentile` 1 / `high_percentile` 99 to 0 / 255, every pixel's channels scaled by the
same factor so hue is kept).

```python
import cv2

from aiimagekit.enhance import correct_exposure

dark = cv2.imread("dark.jpg")
fixed = correct_exposure(dark)  # gamma_auto
gamma = fixed.params["exposure"]["gamma"]
print(round(fixed.before.mean_luma), "->", round(fixed.after.mean_luma), gamma)  # 25 -> 118 0.33

local = correct_exposure(dark, method="clahe", clip_limit=3.0, tile_grid=8)
wide = correct_exposure(dark, method="stretch", low_percentile=0.5, high_percentile=99.5)
print(round(local.after.mean_luma), round(wide.after.mean_luma))  # 52 130

good = correct_exposure(cv2.imread("scene.jpg"))
print(good.applied, good.steps[0].note)  # False: already within tolerance
```

**Pipeline.** `enhance()` runs, in a fixed order, white balance -> denoise -> exposure.
Each step is optional: `None`/`False` skips it, `True` uses its defaults, a string picks the
method, a dict passes options to the step's function (`aiimagekit.color.white_balance`,
`denoise`, `correct_exposure`). Defaults: white balance off, denoise on, exposure on. A
white-balance estimate the library finds unreliable is recorded with `applied=False` and
not applied (pass `{"force": True}` to apply it anyway).

```python
import json

import cv2

from aiimagekit.enhance import enhance

warm = cv2.imread("warm.png")
paper = (40, 40, 160, 120)  # x, y, width, height of the white paper
out = enhance(
    warm,
    white_balance={"reference_region": paper},
    denoise="bilateral",
    exposure={"method": "stretch"},
)
for step in out.steps:  # always in the order white_balance, denoise, exposure
    luma = f"{step.before.mean_luma:.0f} -> {step.after.mean_luma:.0f}"
    print(step.operation, step.method, step.applied, luma)
cv2.imwrite("warm_enhanced.png", out.image)
print(json.dumps(out.to_dict()["steps"][0]["params"], sort_keys=True)[:80], "...")
print(out.note)
```

Keep the original next to the enhanced image: for colour and quality decisions, analyse the
original.

```python
import aiimagekit as aik

ctx = aik.analyze("noisy.png")  # judge the capture on the original
print(ctx.to_dict()["quality"]["noise"]["verdict"])  # fail: the capture is noisy
```

### 4.8 Index a folder of images (dataset)

`aiimagekit.dataset` looks at a whole folder instead of one image. `index_dataset` walks it,
reads labels and splits from the folder layout or from a manifest, and gives every file one
record: an `image_id` (SHA-256 of the file bytes), its path relative to the folder, size,
format, header width/height/mode, label, split and a status. It is the first step before
checking or training on a dataset. It is not imported by `import aiimagekit`:

```python
from pathlib import Path

import numpy as np
from PIL import Image

from aiimagekit.dataset import DatasetIndex, index_dataset

# A small dataset: split folders with one folder per label (any images work).
rng = np.random.default_rng(0)
for split, n in [("train", 4), ("val", 2)]:
    for label in ["round", "square"]:
        folder = Path("shapes") / split / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            pixels = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{i}.png")
Path("shapes/train/round/broken.png").write_bytes(b"not an image")

index = index_dataset("shapes")
print(index.layout)  # split_class_folders
print(index.counts_by_label(), index.counts_by_split())
# {'round': 6, 'square': 6} {'train': 8, 'val': 4}
print([(p.code, p.relpath) for p in index.problems])
# [('file.unrecognised', 'train/round/broken.png')]
print(index.summary())

record = index.records[0]
print(record.relpath, record.image_id[:12], record.width, record.height, record.status)

index.to_jsonl("shapes_index.jsonl")  # lossless: header, records, problems
index.to_csv("shapes_index.csv")  # records only, for spreadsheets and data frames
assert DatasetIndex.from_jsonl("shapes_index.jsonl") == index
```

The summary says what was found, why that layout was chosen, and what to look at:

```text
Dataset index (aiimagekit.dataset_index 1.1.0)
Layout: split_class_folders
  why: every top-level folder holding images is a split name ('train', 'val'): splits from folders
  why: 2 folder name(s) below the split folders hold images: labels from folder names
Files: 13 image file(s) indexed, 12 usable, 1 not usable.
Labels (2): round 6, square 6
Splits: train 8, val 4
...
Caveats:
  - 1 file(s) cannot be used (unrecognised 1).
  - Labels with fewer than 10 usable images: round (6), square (6).
Next steps:
  - Fix or remove the files listed under problems with status not 'ok'.
  ...
```

**Layouts.** With `labels="auto"` and `splits="auto"` (the defaults):

| Folder shape | `layout` | Labels | Splits |
|---|---|---|---|
| `root/<label>/...` | `class_folders` | first folder name | none |
| `root/<split>/<label>/...` | `split_class_folders` | folder below the split | the split folder |
| `root/<split>/...` (images directly in the split folders) | `split_folders` | none | the split folder |
| images directly in `root` | `flat` | none | none |
| `manifest=` given | `manifest` | `label` column | `split` column |

Split folders are `train`, `val`, `test` and the aliases `training`, `valid`, `validation`,
`dev` (-> `val`) and `testing` (any case); they are used only when **every** top-level
folder that holds images is a split name (otherwise all of them are read as labels, and
`layout_reasons` says so). Force a reading with `labels="folders" | "none"` and
`splits="folders" | "none"`. Nested folders below a label folder keep that label.

**Manifest.** A `.csv` (header row) or `.jsonl` file with a `path` column relative to the
root (forward or back slashes) and optional `label`, `split` and `group` columns:

```python
Path("labels.csv").write_text(
    "path,label,split\n"
    "train/round/0.png,round,train\n"
    "val/square/1.png,square,validation\n"
    "missing.png,round,train\n"
    "../elsewhere.png,round,train\n",
    encoding="utf-8",
)
by_manifest = index_dataset("shapes", manifest="labels.csv")
print(by_manifest.layout, [r.relpath for r in by_manifest.records])
# manifest ['train/round/0.png', 'val/square/1.png']
print(sorted({p.code for p in by_manifest.problems}))
# ['manifest.missing_file', 'manifest.outside_root', 'manifest.unlisted_file']
```

Rows pointing to missing files, outside the root or through a symbolic link are reported,
not indexed; images under the root that the manifest does not list are reported as
`manifest.unlisted_file` (info).

**Status and problems.** A record's `status` is `ok` (an allowed format whose header was
read within the load limits), `empty`, `unreadable`, `unrecognised` (not an image),
`unsupported_format` (GIF, HEIF, AVIF or anything outside `LoadLimits.allowed_formats`),
`too_large` (bytes, width, height or pixel count; the decompression-bomb guard of
`load_image`) or `bad_header`. Every problem has a stable code (`PROBLEM_CODES`), a severity
and the relative path; a PNG named `.jpg` is `ok` with a `file.extension_mismatch` warning.
Nothing about one file stops the walk; only bad arguments, a missing root or an unusable
manifest raise `InvalidParameterError`.

**Safety and limits.** Symbolic links are not followed by default (`walk.symlink_skipped`);
with `follow_symlinks=True`, links that leave the root are refused. Hidden entries (names
starting with `.`) and `__MACOSX` folders are skipped. `IndexLimits` caps the files indexed
(200 000), directory entries looked at (1 000 000), folder depth (32) and the manifest
(256 MiB, 200 000 rows); reaching a cap stops the walk and sets `truncated` (the summary
says INCOMPLETE). Pass `load_limits=LoadLimits(...)` to apply the same limits as your
`load_image` calls. Pixel data is never decoded here: `ok` means the header is sound.

**Files.** `to_jsonl` writes one header line (`"type": "header"`: schema id and version,
layout, reasons, settings, counts, caveats), one line per record and one per problem; it
stores no absolute paths and no times, so the same folder gives the same bytes.
`to_dict()` / `to_json()` give the same content as one document, described by
[`docs/dataset_index.schema.json`](dataset_index.schema.json) (`validate_index` checks it).
From a source checkout: `python tools/index_dataset.py shapes --out index.jsonl`.

The index reads headers only and finds identical files only. Decoding every image,
near-duplicates, leakage between splits and class balance are the job of `check_dataset`
(section 4.9). Exact duplicates (same bytes) are already listed by `index.duplicates()`.

### 4.9 Check a dataset: decoding, near-duplicates, leakage, balance

`check_dataset(index, root)` works on a `DatasetIndex` (the folder is not walked again).
Every distinct image (one `image_id`, however many files carry it) is read once, checked
against its SHA-256, decoded by `load_image` under `LoadLimits`, given a 64-bit perceptual
hash and, by default, measured by the quality checks of section 4.2. Then it finds:

- **files that do not decode** although their header is sound (status `decode_failed`;
  also `too_large`, `unsupported_format`, `unreadable`, `changed` when the bytes no longer
  match the index, `outside_root`); never an exception;
- **near-duplicates**: images whose hashes differ in at most `hamming_threshold` of 64 bits
  (default 8): resized, re-compressed, slightly brightened copies, or very similar shots;
- **groups**: every decoded image gets a `group_id`; identical files and near-duplicates
  share one (as do images sharing a manifest `group`). It is the smallest `image_id` of the
  group, so it stays the same when you run the check again or add unrelated images;
- **leakage**: groups with files in more than one split, with the kind of link (`exact`,
  `near`, `declared`), counts per split and example paths;
- **label conflicts**: identical or near-identical images with different labels;
- **per-label numbers**: decoded files, distinct images after merging duplicates, files per
  split, width/height/aspect/megapixels (min, median, max), formats and modes, and per
  quality check how many files were measured and failed (under the thresholds used) and
  the median of its number.

```python
from pathlib import Path

import numpy as np
from PIL import Image

from aiimagekit.dataset import DatasetQA, check_dataset, index_dataset

# A small dataset: split folders, one folder per label, smooth random scenes.
rng = np.random.default_rng(0)


def scene() -> np.ndarray:
    coarse = rng.integers(20, 236, (6, 8, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(coarse).resize((128, 96), Image.BICUBIC))


for split, n in [("train", 6), ("val", 3)]:
    for label in ["round", "square"]:
        folder = Path("shapes") / split / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            Image.fromarray(scene()).save(folder / f"{i}.png")
# Problems a real dataset often has:
original = Image.open("shapes/train/round/0.png")
original.resize((64, 48)).save("shapes/val/round/smaller_copy.jpg", quality=85)  # near copy
Path("shapes/val/square/same_bytes.png").write_bytes(
    Path("shapes/train/round/1.png").read_bytes()  # identical file, other split and label
)
cut = Path("shapes/train/square/0.png").read_bytes()
Path("shapes/train/square/cut.png").write_bytes(cut[: len(cut) // 2])  # pixels cut off

index = index_dataset("shapes")
qa = check_dataset(index, "shapes")  # decodes each distinct image once
print(qa.counts_by_status())
# {'decode_failed': 1, 'ok': 19}
print([(g.links, g.by_split) for g in qa.leaks])
# [(('exact',), {'train': 1, 'val': 1}), (('near',), {'train': 1, 'val': 1})]
print([(c.links, c.by_label) for c in qa.label_conflicts])
# [(('exact',), {'round': 1, 'square': 1})]
print(qa.balance()["by_label"], qa.balance()["imbalance_ratio"])
# {'round': 10, 'square': 10} 1.0
print(qa.summary())

groups = qa.group_ids(index)  # relpath -> group_id (None for unusable files)
print(groups["train/round/0.png"] == groups["val/round/smaller_copy.jpg"])  # True

qa.to_jsonl("shapes_qa.jsonl")  # header, image, class, leak and label_conflict lines
assert DatasetQA.from_jsonl("shapes_qa.jsonl") == qa
```

The summary lists what was found and what to do (shortened):

```text
Dataset QA (aiimagekit.dataset_qa 1.1.0)
Index: 21 file(s), 0 not usable in the index; 20 distinct image(s) checked, 19 decoded.
Not decoded: decode_failed 1
Duplicates: 1 image(s) in more than one file; 1 near-duplicate cluster(s) (Hamming <= 8 of 64 bits, multi_index_9_blocks, 18 comparisons); 18 group(s), 1 with more than one image.
Leakage between splits: 2 group(s)
Label conflicts: 1 cluster(s)
Labels (decoded): round 10, square 10; largest / smallest 1.00
  'round': 10 decoded, 9 distinct; median 0.012288 MP, aspect 1.3333-1.3333; blur fail 100%, ...
...
Next steps:
  - Re-export or remove the images whose status is not 'ok' (decode_failed, changed, ...), then index again.
  - Use group_id as the group column when splitting or cross-validating, so identical and near-identical images never straddle folds.
  - Move each group listed under leaks into a single split (or re-split by group_id) and measure again: scores from the current split are optimistic.
  ...
```

(The blur check fails on these scenes because they are smooth by construction; on your own
photos the quality numbers are what section 4.2 describes.)

**Splitting without leakage.** Pass the group column to any group-aware splitter, so all
files of one group land in the same fold, for example with scikit-learn (not a dependency
of this library):

```python
from sklearn.model_selection import GroupKFold

usable = [r for r in index.records if groups[r.relpath] is not None]
folds = GroupKFold(n_splits=5).split(usable, groups=[groups[r.relpath] for r in usable])
```

**Threshold and speed.** Measured on generated scenes: resizing to half or double size,
JPEG quality 60 and +15 brightness move the hash by at most 2 bits, a combination of the
three by at most 2, a 2 % crop by up to 6; different scenes were 10 bits apart at the
closest over 44 850 pairs (median 32), a mirror image about 30. Raise the threshold to find
heavier edits (more false matches), lower it to be stricter; 0 joins identical hashes only.
Near-uniform images (`low_detail`) are never joined by the hash. Clusters are linked in a
chain (A close to B and B close to C join A and C), so a cluster is a candidate to look at,
not proof. On a 4-core laptop CPU: about 7 ms per 640 x 480 JPEG without quality checks
(`quality=False`) and 120 ms with them; the near-duplicate search compared 200 000 random
hashes in about 26 s (1.3 x 10^9 comparisons). Similar images share hash blocks and cost
more; `QALimits.max_pair_checks` (2 x 10^9) stops the search and says so.

**Limits.** `QALimits` caps distinct images decoded (200 000; the rest are `not_checked`),
hash comparisons, example paths per finding (5) and findings listed (10 000; the totals
`leaks_total` / `label_conflicts_total` stay exact). A cap reached is in `limits_reached`,
the caveats and the summary (INCOMPLETE).

**Files.** `to_jsonl` writes one header line (schema, settings, counts, balance, caveats,
next steps, `index_fingerprint`), then one line per image (`"type": "image"`, keyed by
`image_id`), per label (`class`), per leak and per label conflict. No absolute paths, times
or user names: the same index and files give the same bytes. `index_fingerprint(index)`
tells whether a QA file belongs to an index. JSON Schema:
[`docs/dataset_qa.schema.json`](dataset_qa.schema.json) (`validate_qa` checks it). From a
source checkout: `python tools/check_dataset.py shapes --out qa.jsonl` (exit code 1 when an
image cannot be used, a limit was reached or images leak between splits).

### 4.10 Image features as a table (records)

`build_records(index, qa)` turns a checked dataset into a table a tabular machine-learning
library can train on: **one row per distinct usable image** (QA status `ok`; images that do
not decode are left out and counted), joined with the index and the QA on `image_id`, with
classical image features as columns. Every column has a **role** from a closed set, written
to a sidecar `schema.json` next to the CSV, so that the tool reading it knows what it may
train on:

| Role | Columns | Use |
|---|---|---|
| `id` | `image_id` | row key; never a model input |
| `path` | `relpath` (the image's first file) | find the file; never a model input |
| `target` | `label` | what to predict (empty: unlabelled) |
| `group` | `group_id` (section 4.9) | keep a group in one fold |
| `split` | `split` | the dataset's own split; re-split by group when it leaks |
| `feature` | `feat.<family>.<name>` | the model inputs, and nothing else |
| `qa` | `status`, `cluster_id`, `low_detail`, `leak`, `label_conflict`, the quality verdicts and numbers | filter rows; never a model input |
| `meta` | `n_files`, `format`, `mode`, `width`, `height`, `phash` | facts about the file |

The features (`aiimagekit.features`, numpy and OpenCV only, no model) have a fixed length
for any image size and stable names. All but `size` are computed on a working copy whose
longer side is 256 pixels:

| Family | Values | What | Normalisation |
|---|---|---|---|
| `color` | 24 | CIELAB mean and spread of L*, a*, b*; mean chroma; share of chromatic pixels; 8-bin L* histogram; 8-bin hue histogram | Lab units / 100; histogram shares |
| `texture` | 10 | rotation-invariant uniform local binary patterns (8 neighbours) | shares, sum 1 |
| `edges` | 10 | mean gradient, edge density, 8-bin gradient orientation histogram | magnitude / (4 x 255); shares |
| `hog` | 144 | histogram of oriented gradients of a 64 x 64 grey copy (OpenCV) | L2-Hys per block |
| `size` | 3 | log2 width, height and aspect (opt-in) | log2 |

The default is `color`, `texture`, `edges`, `hog` (188 values). `size` is opt-in because
image size often differs between labels for reasons other than the content (devices,
sources); the quality numbers stay `qa` columns unless you ask for them as features with
`include_quality_as_features=True` (copied into `feat.quality.*`), for the same reason.

To decode each file only once, pass a `FeatureCollector` to `check_dataset` and then to
`build_records`:

```python
from pathlib import Path

import numpy as np
from PIL import Image

from aiimagekit.dataset import (
    FeatureCollector,
    build_records,
    check_dataset,
    index_dataset,
    read_records,
)

# A small dataset: two labels told apart by the direction of their stripes (any images work).
rng = np.random.default_rng(0)


def stripes(direction: str) -> np.ndarray:
    h, w = rng.integers(64, 160, 2)
    y, x = np.mgrid[0:h, 0:w]
    wave = np.sin((y if direction == "across" else x) * rng.uniform(0.2, 0.6))
    light, dark = rng.integers(140, 256, 3), rng.integers(0, 100, 3)
    return np.where(wave[..., None] > 0, light, dark).astype(np.uint8)


for split, n in [("train", 12), ("val", 4)]:
    for label in ["across", "down"]:
        folder = Path("stripes") / split / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            Image.fromarray(stripes(label)).save(folder / f"{i}.png")

index = index_dataset("stripes")
collector = FeatureCollector()  # default families: color, texture, edges, hog
qa = check_dataset(index, "stripes", on_decoded=collector)  # one decode per image
records = build_records(index, qa, features=collector)
print(len(records.rows), len(records.feature_columns))
# 32 188
print(records.columns_with_role("target"), records.columns_with_role("group"))
# ('label',) ('group_id',)
print(records.feature_columns[:3])
# ('feat.color.l_mean', 'feat.color.l_std', 'feat.color.a_mean')
print(records.summary())

records.write("stripes_records")  # records.csv + schema.json
assert read_records("stripes_records") == records
```

The summary:

```text
Image records (aiimagekit.records 1.1.0)
Rows: 32 usable image(s); excluded: none
Columns: id 1, path 1, target 1, group 1, split 1, feature 188, qa 14, meta 6
Features: 188 (color 24, texture 10, edges 10, hog 144)
Labels: across 16, down 16
Groups: 32
Next steps:
  - Train on the columns whose role is 'feature' (schema.json) and nothing else: image_id, relpath, split and the qa/meta columns identify or describe files and must never be model inputs.
  - Use label as the target and group_id as the group column (for example GroupKFold), so identical and near-identical images never straddle folds.
  - Filter rows on the qa columns (for example blur_verdict, low_detail) if you want; do not train on them.
  - These classical features (colour, texture, edges, HOG) are a baseline; learned embeddings from a pre-trained network are usually more accurate and are a separate optional extra, not in this version.
```

`schema.json` describes every column (shortened):

```json
{
  "schema": "aiimagekit.records",
  "schema_version": "1.1.0",
  "producer": {"name": "aiimagekit", "version": "0.1.0a1"},
  "index_fingerprint": "...",
  "rows": 32,
  "files": {"csv": {"name": "records.csv", "sha256": "...", "bytes": 45415}, "parquet": null},
  "columns": [
    {"name": "image_id", "role": "id", "dtype": "string", "nullable": false,
     "description": "SHA-256 of the file bytes (the index image_id)",
     "family": null, "normalisation": null},
    {"name": "feat.color.l_mean", "role": "feature", "dtype": "float64", "nullable": false,
     "description": "CIELAB (D65, sRGB) statistics and histograms of the working image",
     "family": "color",
     "normalisation": "L*, a*, b* and chroma in CIELAB units / 100 (L* in [0, 1], ..."},
    "..."
  ],
  "feature_families": [{"name": "color", "dims": 24, "...": "..."}, "..."],
  "settings": {"features": ["color", "texture", "edges", "hog"],
               "include_quality_as_features": false},
  "excluded": {},
  "caveats": [],
  "next_steps": ["..."],
  "guidance": {"summary": "32 row(s), 188 feature column(s), 32 group(s), ...",
               "caveats": [], "next_steps": ["..."]}
}
```

**Training on it.** Select the inputs by role, never by guessing from names, and group the
folds by `group_id`. With pandas and scikit-learn (neither is a dependency of this library):

```python
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

schema = json.load(open("stripes_records/schema.json", encoding="utf-8"))
role = {c["name"]: c["role"] for c in schema["columns"]}
features = [name for name, r in role.items() if r == "feature"]
text = {c["name"]: str for c in schema["columns"] if c["dtype"] == "string"}
frame = pd.read_csv("stripes_records/records.csv", dtype=text, keep_default_na=False)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
scores = cross_val_score(
    model, frame[features], frame["label"], groups=frame["group_id"], cv=GroupKFold(n_splits=4)
)
print(len(features), scores.mean())
# 188 1.0
```

(The stripes are easy on purpose; on real images expect much less, see below.)

**Other ways in.** `build_records(index, qa, features=["color", "size"], root="stripes")`
decodes the images again instead of using a collector (for a QA read from a file): each
file's SHA-256 is checked again and an image that changed or no longer decodes is left
out (`excluded`, `recheck_*`). A QA built on another index is refused
(`index_fingerprint` differs). `features=[]` writes the QA columns only.
`aiimagekit.features.extract_features(bgr)` gives the features of one in-memory image.

**Files.** `write(folder)` writes `records.csv` (UTF-8 without BOM, header row, `\n` line
ends, empty cell = no value, `true`/`false`) and `schema.json` (sorted keys, no absolute
paths or times: the same records give the same bytes); `write(folder, parquet=True)` adds
`records.parquet` when the optional `pyarrow` package is installed. A text cell starting
with `=`, `+`, `-`, `@`, a tab or a carriage return (or an apostrophe) is written with an
apostrophe in front, so a spreadsheet program does not run it as a formula; numbers are
never escaped, and `read_records` removes the apostrophe again. `schema.json` names the
CSV's SHA-256, and `read_records` refuses a CSV that does not match it. JSON Schema of the
sidecar: [`docs/records.schema.json`](records.schema.json) (`validate_records_schema` also
checks the closed role set, exactly one `id` column, and that a column is a `feature`
exactly when its name starts with `feat.`). From a source checkout, index, check and
records in one command: `python tools/build_records.py stripes --out stripes_records`
(exit code 1 when an image was excluded, a limit was reached or images leak between
splits).

**Speed.** On a 4-core laptop CPU the default features cost about 21 ms per 640 x 480 image
on top of the 7-8 ms decode (colour 16 ms, edges 6, texture 4, HOG 2) and about 70 ms for a
12 MP image already in memory. The collector keeps about 1.5 kB per image in memory.

**What it is not.** These are classical, hand-designed features: a baseline that captures
colour, texture and edge direction, not what an object is. Learned embeddings from a
pre-trained network are usually far more accurate on real photos; they need a model
download and are a separate optional extra, not in this version (limitations L21).

### 4.11 Guidance: summary, caveats, next steps

Every result you get back as a whole carries the same plain-language block,
`Guidance(summary, caveats, next_steps)`: `VisualContext`, `DatasetIndex`, `DatasetQA` and
`ImageRecords` each have a `guidance()` method, and their JSON (`to_dict()`, the JSONL
header, the records `schema.json`) holds it under the key `guidance`. The shape is the
same as the guidance block of the sister tabular library, so a program or an agent can
read both the same way.

```python
import aiimagekit as aik

ctx = aik.analyze("blurred.jpg")
g = ctx.guidance()
print(g.summary)
for text in g.caveats:
    print("caveat:", text)
for text in g.next_steps:
    print("next:", text)
print(sorted(ctx.to_dict()["guidance"]))
# Verdict fail: 1 error, 0 warning and 0 info finding(s).
# caveat: Image quality: blurred (score 0.930 > 0.5). Edges, fine detail and any size or colour measured on them are unreliable.
# next: Retake the photo with the camera steady and in focus; if only part of the image matters, measure blur there (AnalysisConfig.blur_region).
# ['caveats', 'next_steps', 'summary']
```

For a dataset, the block repeats `caveats()` (their messages) and `next_steps()`:

```python
from aiimagekit.dataset import check_dataset, index_dataset

index = index_dataset("shapes")
qa = check_dataset(index, "shapes", quality=False)
print(index.guidance().summary)
print(qa.guidance().summary)
print(qa.to_dict()["guidance"]["next_steps"][0])
# 13 image file(s) indexed (split_class_folders layout), 12 usable, 2 label(s), 2 caveat(s).
# 12 distinct image(s) checked, 12 decoded; 0 leak group(s), 0 label conflict(s), 0 near-duplicate cluster(s); 1 caveat(s).
# Use group_id as the group column when splitting or cross-validating, so identical and near-identical images never straddle folds.
```

**Where the words come from.** One table, `aiimagekit.guidance.WORDING`, keyed by the
stable codes the library emits: the finding codes of a single image (`quality.*`,
`geometry.*`, `color.*`, `input.*`), the dataset caveat codes (`dataset.*`, `qa.*`,
`records.*`), a few advice entries (`<family>.advice.*`) and one summary per result. Each
entry has a fixed `meaning`, a caveat template and, where an action helps, a next step.
`FINDING_CODES` and the caveats are read from it, so a wording change is made once; a test
fails when an emitted code has no entry.

```python
from aiimagekit.guidance import caveat_text, codes_of_kind, meaning, next_step_text

print(len(codes_of_kind("finding")), len(codes_of_kind("caveat")))
print(meaning("qa.split_leakage"))
print(next_step_text("quality.glare"))
print(caveat_text("records.few_groups", count=3))
# 18 47
# identical or near-identical images sit in more than one split
# Change the angle of the camera or the light (or use diffuse light) and retake; if only part of the image matters, limit the check to it (AnalysisConfig.glare_region).
# Only 3 group(s): grouped cross-validation needs at least as many groups as folds.
```

**How to read it.** An empty `caveats` list means none of the known risky cases was
detected, not that the result is sound for every use. Next steps are suggestions in order
of importance; the measurements and verdicts stay the evidence. The `caveats` and
`next_steps` keys that the dataset JSON already had are unchanged; `guidance` is optional
in every JSON Schema, so results written by earlier versions still validate.

### 4.12 Capabilities for agents and tools

`aiimagekit.capabilities` describes every public operation in a machine-readable form, so
an agent (or any tool runner) can discover what the library does, which arguments each
operation takes, what comes back, and which calls need a person's approval. Nothing runs
until you call it.

```python
from aiimagekit import capabilities as caps

for c in caps.list_capabilities():
    print(c.id, "(gated)" if c.gated else "")

entry = caps.get_capability("image.dataset.index").to_dict()
print(entry["outputs"], entry["side_effects"], entry["gated"])
print(entry["limits"]["IndexLimits"]["max_files"])

tools = caps.export_tools("input_schema")  # also "json_schema", "function_parameters"
print(tools[0]["name"], sorted(tools[0]["input_schema"]["properties"]))
print(caps.validate_arguments("image.analyze", {"source": "scene.jpg", "zoom": 2}))

ctx = caps.call("image.analyze", {"source": "dark.jpg"})
print(caps.result_to_json(ctx)["guidance"]["summary"])

try:
    caps.call("image.dataset.index", {"root": "shapes"})
except caps.ApprovalRequiredError as exc:
    print(exc.code)

# After a person approved reading the folder:
results = {}
results["index"] = caps.call("image.dataset.index", {"root": "shapes"}, approve=True)
results["qa"] = caps.call(
    "image.dataset.check",
    {"index": {"$step": "index"}, "root": "shapes", "quality": False},
    results=results,
    approve=True,
)
print(caps.result_to_json(results["qa"])["schema_version"])
# image.analyze
# image.clean_copy (gated)
# image.dataset.check (gated)
# image.dataset.index (gated)
# image.dataset.records.build (gated)
# image.dataset.records.read
# image.dataset.records.write (gated)
# image.evaluate
# image.evaluate_folder (gated)
# image.features
# image.load
# image.quality
# {'type': 'DatasetIndex', 'schema': 'aiimagekit.dataset_index', 'schema_version': '1.1.0', 'pointer': None} ['reads_folder'] True
# 200000
# image__analyze ['source']
# ["arguments: unknown key 'zoom'"]
# Verdict fail: 1 error, 0 warning and 0 info finding(s).
# capability.approval_required
# 1.1.0
```

**What an entry holds** (`Capability.to_dict()`, schema `aiimagekit.capability/1`, JSON
Schema [`docs/capability.schema.json`](capability.schema.json)): `id`, `engine`,
`function`, `summary` (the docstring's first paragraph), `inputs` (JSON Schema of the
arguments object, with types, enums, defaults and descriptions read from the code; limit
and threshold objects are nested objects with their defaults), `parameters` (how each
argument is supplied: a value, an image path, a folder, a file read or written, or an
earlier result `{"$step": "<name>"}`), `hidden_parameters` (left at their defaults, with
the reason; for example the `AnalysisConfig` of `analyze`, which holds regions and
layouts: use the Python API for it), `outputs` (Python type, schema id and version, or the
part of a schema it matches), `limits` (limit classes with their defaults), `codes`
(finding, caveat or problem code families), `errors` (error codes), `side_effects`
(`reads_file`, `reads_folder`, `writes_files`), `gated` and `gate_reason`, `privacy`,
`preconditions`, `example`, `extra` / `param_extras` (optional packages: only
`parquet=True` of `image.dataset.records.write` needs `pyarrow`) and `available`.

**The gate rule.** A capability is gated when it reads a whole folder (which may hold
private photos) or writes files: `image.dataset.index`, `image.dataset.check`,
`image.dataset.records.build` (it decodes the folder again), `image.dataset.records.write`,
`image.evaluate_folder` and `image.clean_copy`. `call` raises `ApprovalRequiredError`
(code `capability.approval_required`) unless `approve=True`; set it only after a person
said yes. Single-image capabilities read one file and are not gated. Metadata is reported
as kinds and flags (`input.identifying_metadata`, GPS present or not), never as values.

**Availability.** `caps.available()` lists what can run here now, asking
`importlib.util.find_spec` (nothing optional is imported); `caps.installed_extras()` says
whether the optional `parquet` group (`pyarrow`) is present. From a source checkout,
`python tools/capabilities.py` prints the whole registry as JSON and
`python tools/capabilities.py --tools input_schema` the tool definitions.

What it does not do: plan, schedule or decide anything. It describes, checks arguments
and calls one operation at a time; chaining is the caller's `results` mapping.

## 5. Deciding accept or retake

Rules of thumb:

1. **The top `verdict` follows the finding severities.** It is `fail` only when an
   `error` finding is present (blurred, under- or overexposed, glare, chart calibration
   failed). Some `error` findings come with `not_measured` instead (missing markers, a chart
   that could not be measured): the library could not judge, which is not a pass. Checks
   whose failure is a `warning` finding are *advisory*: noise, the white reference and
   chart-free white balance keep their own `fail` verdict and are listed in
   `quality.warnings` / `color.warnings`, but they do not make the section or top verdict
   `fail`. A noisy-but-sharp photo is therefore `pass` with a `quality.noise` warning
   ("pass with warnings"). Still decide from finding codes and the per-check verdicts you
   require: your application may treat a warning as a retake.
2. **`not_measured` is not a pass.** It means the library could not judge: a flat image has
   no blur score, a marker layout found too few markers, a white balance estimate was
   withheld. A flat grey image returns `not_measured` with *no findings at all*, so "no
   findings" does not mean "good" either.
3. **Map codes to your own messages.** Codes are stable; `message` texts are English
   diagnostics and may change.

```python
import numpy as np

import aiimagekit as aik

RETAKE = {  # codes that, for this application, mean "take the photo again"
    "quality.blur": "Hold the camera still and refocus.",
    "quality.motion_blur": "Hold the camera still.",
    "quality.underexposed": "Too dark: add light.",
    "quality.overexposed": "Too bright: avoid direct light.",
    "quality.glare": "Reflections: change the angle.",
    "geometry.no_markers": "Keep all markers in the frame.",
}
WARN = {
    "quality.noise",
    "geometry.pose_extrapolated",
    "geometry.pose_inconsistent",
    "color.white_balance_unreliable",
}
REQUIRED = ["blur", "exposure"]  # quality checks that must have been measured


def decide(ctx: aik.VisualContext) -> tuple[str, list[str]]:
    d = ctx.to_dict()
    codes = [f.code for f in ctx.findings]
    retake = [RETAKE[c] for c in codes if c in RETAKE]
    if retake:
        return "retake", retake
    unmeasured = [c for c in REQUIRED if d["quality"][c]["verdict"] == "not_measured"]
    if unmeasured:
        return "review", [f"could not measure: {', '.join(unmeasured)}"]
    return "accept", [c for c in codes if c in WARN]


for name in ["scene.jpg", "blurred.jpg", "noisy.png", "dark.jpg"]:
    print(name, decide(aik.analyze(name)))
flat = np.full((300, 400, 3), 128, np.uint8)  # featureless: nothing to judge
print("flat", aik.analyze(flat).verdict.value, decide(aik.analyze(flat)))
```

Here `noisy.png` has top-level verdict `pass` with a `quality.noise` warning (its
`quality.noise.verdict` is `fail`, `quality.warnings` is `["noise"]`) and is accepted with
that warning, and the flat image (`not_measured`, no findings) is sent to review instead of
being accepted. To make noise a retake reason for your application, add `quality.noise` to
`RETAKE`.

| Case | `quality.failing` | `quality.warnings` | Findings | Top `verdict` |
|---|---|---|---|---|
| sharp, noisy | `["noise"]` | `["noise"]` | `quality.noise` warning | `pass` |
| blurred | `["blur"]` | `[]` | `quality.blur` error | `fail` |
| blurred and noisy | `["blur", "noise"]` | `["noise"]` | `quality.blur` error, `quality.noise` warning | `fail` |
| flat (featureless) | `["blur"]` | `[]` | none | `not_measured` |

An advisory failure never turns `not_measured` into `pass`: a flat image that also fails
the noise limit is still `not_measured`.

### Finding codes

Every code `analyze` can emit (`aiimagekit.context.FINDING_CODES`). Severity is the one
`analyze` assigns.

| Code | Severity | Meaning | Typical action |
|---|---|---|---|
| `quality.blur` | error | re-blur score above `max_blur_score` | retake (steady, refocus) |
| `quality.motion_blur` | warning | blur is strongly directional (only together with `quality.blur`) | retake, hold still |
| `quality.underexposed` | error | too dark, or shadows crushed | retake with more light |
| `quality.overexposed` | error | too bright, or highlights clipped | retake, avoid direct light |
| `quality.glare` | error | specular highlights above the allowed area | change angle; if the subject itself is white and clipped, use `glare_region` or raise `GlareThresholds.min_value` |
| `quality.noise` | warning | noise sigma above limit | accept or retake per use; check blur alongside |
| `geometry.no_markers` | error | marker layout given, fewer than `min_markers` found | retake with markers in view |
| `geometry.pose_extrapolated` | warning | pose rests on fewer than `well_supported_markers` (3) | accept with care far from the markers |
| `geometry.region_unmapped` | warning | a `PlaneRegion` was given but no plane pose was found | those regions are not measured; fix the marker detection first |
| `geometry.pose_inconsistent` | warning | fewer than half the marker corners fit the pose, or the RMS error over all corners (`reprojection_rms_all_px`) exceeds the inlier threshold (`ransac_px`, 5 % of the marker side, at least 3 px) | lens distortion (wide-angle) or bad detections: do not trust plane measurements; retake from further away |
| `geometry.no_quad` | warning | quad detection requested, none found | retake or fall back |
| `color.not_calibrated` | error | chart given but not measurable (no pose, patches unusable) | retake with chart and markers in view |
| `color.calibration_failed` | error | chart CIEDE2000 after correction above limits | retake; check light and chart values |
| `color.white_reference_failed` | warning | the white reference shows a cast, bad exposure or uneven light | retake or white-balance |
| `color.white_balance_unreliable` | warning | chart-free white balance not applied or flagged | mark a neutral reference surface |
| `color.cast_estimated` | info | the light has a colour cast (chart-free, relative) | informational |
| `input.warning` | info | something was changed or assumed while loading (e.g. 16-bit reduced, alpha dropped, bad ICC, only the first of several frames used) | log |
| `input.identifying_metadata` | info | file carries identifying metadata (e.g. GPS); kinds only | keep or share a clean copy (`save_clean`) instead of the original |

## 6. Errors

Every error the library raises on purpose derives from `aik.AIImageKitError` and carries a
stable class-level `code`. The registry `ERROR_CODES` (code -> class) is exported from the
top-level package (`aik.ERROR_CODES`, the same object as `aiimagekit.core.ERROR_CODES`).
`DetectionError` is the only error class not exported at the top level (use
`aiimagekit.core.DetectionError`).

| Code | Class | When |
|---|---|---|
| `error` | `AIImageKitError` | base class |
| `load.failed` | `ImageLoadError` | the input could not be decoded (corrupt, truncated, empty) |
| `load.unsupported_format` | `UnsupportedFormatError` | format not recognised or not on the allow-list (HEIC, GIF, PDF...) |
| `limit.exceeded` | `ResourceLimitError` | a configured resource limit was exceeded (base of limit errors) |
| `limit.image_too_large` | `ImageTooLargeError` | byte, width, height, pixel or frame limit, including bombs; also an `ImageLoadError` |
| `input.invalid_image` | `InvalidImageError` | an array is not a usable image (dtype not `uint8`, wrong shape, empty) |
| `input.invalid_parameter` | `InvalidParameterError` | a parameter is out of range (also a `ValueError`) |
| `detection.failed` | `DetectionError` | a detector had to produce a result and could not (in `aiimagekit.core`) |

`ResourceLimitError` (and so `ImageTooLargeError`) has four fields: `limit_name`
(`max_bytes`, `max_width`, `max_height`, `max_pixels`, `max_frames`, or `decoder_max_pixels`
when the image decoder's own bomb guard fired first), `limit_value`, `observed_value` (`None`
when it was not reported) and `unit`. Messages never contain pixel data or metadata values,
and errors survive pickling (safe across worker processes).

```python
import numpy as np

import aiimagekit as aik


def load_or_explain(source, limits: aik.LoadLimits) -> str:
    try:
        aik.analyze(source, aik.AnalysisConfig(limits=limits))
    except aik.ResourceLimitError as exc:  # catch before ImageLoadError: it is both
        return f"{exc.code}: {exc.limit_name}={exc.observed_value} > {exc.limit_value} {exc.unit}"
    except aik.UnsupportedFormatError as exc:
        return f"{exc.code}: {exc}"
    except aik.AIImageKitError as exc:
        return f"{exc.code}: {exc}"
    return "ok"


limits = aik.LoadLimits(max_pixels=100_000)
print(load_or_explain("scene.jpg", limits))  # limit.image_too_large: max_pixels=480000 > ...
print(load_or_explain(b"GIF89a" + bytes(50), aik.LoadLimits()))  # load.unsupported_format
print(load_or_explain(open("scene.jpg", "rb").read()[:2000], aik.LoadLimits()))  # load.failed
print(load_or_explain(np.zeros((10, 10, 3), np.float32), aik.LoadLimits()))  # invalid_image
print(sorted(aik.ERROR_CODES))
```

A web upload pattern: `ImageTooLargeError` -> HTTP 413, `UnsupportedFormatError` -> 415, any
other `AIImageKitError` -> 400 (see `docs/INTEGRATION.md`).

## 7. Accuracy and limits in plain words

The full list is in `docs/limitations.md`; the essentials:

- **No real-photo evidence yet.** Every accuracy number comes from synthetic images with
  known ground truth. Default thresholds (blur 0.5, noise 6, exposure, glare 1 %,
  white-reference and calibration limits) are **provisional**: calibrate them on your own
  photos ([4.6](#46-evaluate-a-folder-of-your-own-photos)).
- **Blur depends on content.** The score judges the finest detail present. Smooth surfaces
  (a plain wall, sky, an empty board) read as blurred even when sharp. The opposite
  exception: a **fine, near-pure periodic pattern** (stripes or a checkerboard with a period
  of about 6 px or less) can still **pass when blurred**, because blur leaves it as a
  sinusoid that never scores above 0.5. Sensor noise counts as detail, so a blurred noisy
  photo can pass: read `noise.sigma` alongside blur. Use the blur verdict on textured
  subjects, or compare frames of the same subject.
- **Glare means "bright, colourless and clipped somewhere".** A correctly exposed white
  object passes, but a clipped white surface still counts, and a highlight the camera did not
  clip is missed. Use `glare_region` or raise `GlareThresholds.min_value` (section 4.2).
- **Noise** includes some texture: on busy textures it is overestimated.
- **Geometry has no lens-distortion model.** Wide-angle phone lenses bend lines; expect
  larger reprojection errors. Few markers on one side of the plane extrapolate.
- **Chart-free colour is relative, never absolute.** White balance removes the colour cast
  of the light; it does not make colours colorimetrically correct. It assumes your reference
  surface is truly neutral (off-white or cream paper gives a wrong answer the library cannot
  detect), that there is one light (window plus lamp cannot be fixed by one correction), and
  it does not undo the camera's own processing. On real photos, expect estimation errors of
  several degrees, not the fractions of a degree measured on synthetic scenes. Prefer a
  marked neutral reference surface over pure estimation. Every result carries
  `accuracy` = relative.
- **Absolute colour needs a chart** with reference values from its vendor or a measurement;
  even then, the result is display-referred sRGB, not a spectral measurement.
- **Formats.** No HEIC/HEIF/AVIF (refused even with a decoder plugin installed; decode
  them yourself and pass the array); alpha is dropped (not composited); only the first
  frame of multi-frame files is analysed.
- **Metadata** is reported by kind, from standard containers only. `save_clean` writes a copy
  with none of it (pixels and colour profile only), re-encoded, 8-bit, first frame only.
- **Enhancement changes what is measured.** Denoised, white-balanced or exposure-corrected
  images are for display or downstream use; measure colour and judge quality on the
  original. Denoising can hide blur. Non-local means is slow: about 3.5 s per megapixel on
  a 4-core desktop CPU (bilateral about 0.5 s); downscale large images first when they are
  only for display.
- **Dataset index** reads headers only (a file whose pixel data is cut off can still be
  `ok`), finds exact duplicates only (a re-saved or resized copy has another `image_id`),
  and takes labels from the first folder level only (limitations L19).
- **Dataset check** finds near-duplicates by a 64-bit perceptual hash: mirrored, rotated
  or heavily cropped copies are not found, and very similar but different shots can be
  joined; clusters are candidates to look at (limitations L20).
- **Image records** carry classical features (colour, texture, edges, HOG): a baseline, not
  learned embeddings; train on the `feature` columns only and group folds by `group_id`
  (limitations L21).
- **Performance.** On a 4-core laptop CPU, 12 MP: about 0.5 s for the quality checks on an
  array, 1.6 s from JPEG bytes, and 8-11 s with chart-free white balance (limitations L12;
  measure on your hardware with `python tools/benchmark_analyze.py`); markers and charts add
  time. `analyze` is CPU-bound, deterministic and holds no
  global state: run it in a worker for large uploads; it is safe in threads and processes.

## 8. FAQ

**Is `verdict == "pass"` enough to accept a photo?**
No. Decide from finding codes and the verdicts of the checks you require; treat
`not_measured` as "unknown" ([section 5](#5-deciding-accept-or-retake)).

**My photo of a plain wall or white sheet fails blur. Is it blurred?**
Probably not: smooth content has no fine detail to judge. Measure blur on a textured part of
the image, or raise `max_blur_score` for that use case.

**A photo of a white object fails glare.**
Since D-039 a bright region needs a clipped core (a pixel >= 250) to count, so a correctly
exposed white or light-grey matte subject passes. If it still fails, the subject is clipped
somewhere: check `exposure.highlights`, limit glare to the surface of interest or leave the
subject out with `AnalysisConfig(glare_region=...)` (section 4.2), or raise
`GlareThresholds.min_value`.

**Do I need a colour chart?**
No. The default colour path is chart-free white balance (relative). A chart is only needed
for absolute colour, and then you must supply its reference Lab values.

**Why is my white balance `not_measured` or `color.white_balance_unreliable`?**
The scene does not fit the estimation method (mostly one colour, clipped, too few edges), the
methods disagree by more than 5 degrees, or the reference region is clipped or not uniform.
Mark a neutral reference region that is evenly lit and not overexposed.

**Can I pass RGB arrays (from Pillow) instead of BGR?**
Convert first: `bgr = np.ascontiguousarray(rgb[:, :, ::-1])`. Arrays must be `uint8`
(white balance and illuminant estimation also accept `uint16`). Or pass the file / bytes and
let `load_image` decode it.

**How do I get pixels per millimetre?**
Put markers of known size and position on the plane, build a `MarkerLayout` in millimetres,
then use `local_scale(pose.plane_to_image, points_mm)` or read
`geometry.plane_pose.px_per_unit_at_image_centre`. The scale varies across a tilted plane.

**Can it read HEIC photos from iPhones?**
No; convert to JPEG first (or set the camera to "most compatible").

**Does it send images anywhere?**
No. There is no network code in the package (a test enforces it).

**Is it thread-safe?**
Yes: `analyze` is pure and keeps no global state. Build `AnalysisConfig` once and reuse it
(it is immutable).

**How stable is the output?**
The `VisualContext` dict follows schema `aiimagekit.visual_context` 1.x: additive changes
only within major version 1. Finding and error codes are stable identifiers. The library
itself is an alpha (0.1.0a1): Python function signatures may still change; check
`CHANGELOG.md` when you move the pin.

**Should I denoise or brighten a photo before `analyze()`?**
No. Analyse the original: enhancement changes the measured colour, exposure and noise, and
denoising can make a blurred photo pass. Enhance afterwards, for display
([4.7](#47-enhancing-images)).

**Where do I report a wrong verdict?**
Open an issue with the measured values from `ctx.to_dict()` (not the photo, if it is
private) and what you expected.
