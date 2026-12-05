# Core Image Contract

| Field | Value |
|---|---|
| Status | **PROPOSED — NOT IMPLEMENTED** except where a row says "exists on mvp-a" (read at `18c665e`) |
| Scope | The types every capability consumes and produces: image buffer, load record, measurements and verdicts, results, errors, schema versions, the VisualContext envelope |
| Principle | Plain stdlib dataclasses (frozen, slots) + StrEnum + Protocols; NumPy arrays for pixels; no pydantic; every result has `to_dict()` with canonical JSON (AIDatasetKit lesson) |

## 1. Contract rules

| ID | Rule |
|---|---|
| C-1 | Pixels cross API boundaries as `numpy.ndarray`. Input validators accept uint8 H×W (gray) or H×W×3 (BGR) and convert explicitly; nothing is silently reinterpreted (exists on mvp-a: `as_bgr`) |
| C-2 | Every function that returns a judgement returns `Measurement` objects (value, limit, comparison, unit, verdict). A missing measurement is `NOT_MEASURED`, never `PASS` (exists on mvp-a, MVP-A D-014) |
| C-3 | Results are `@dataclass(frozen=True, slots=True)`. Results never hold references to input pixel arrays unless the field is documented as an image output |
| C-4 | `to_dict()` returns JSON-safe types only (no NaN/Inf: non-finite values become `null` plus a note), floats rounded to a documented precision (mvp-a rounds to 6 decimals) |
| C-5 | Every serialised result carries `schema` (`name`, `version`) independent of the package version. Additive change = minor bump; removal or rename = major bump. A test fails if a dataclass's serialised shape changes without a version bump (AIDatasetKit pitfall 5) |
| C-6 | Coordinates: pixel centres at integer coordinates, x right, y down, origin top-left of the **upright** image (after EXIF orientation). Polygons are float64 (N, 2). Boxes are `(x0, y0, x1, y1)` half-open in pixels |
| C-7 | Colour: internal BGR uint8 is assumed **sRGB-encoded** after the loader's ICC conversion. Colour maths states its space in the result (`"linear_srgb"`, `"cielab_d65"`) |
| C-8 | Units: lengths carry an explicit unit (`px`, `mm`) and, when physical, an uncertainty and the calibration it depends on (§5) |
| C-9 | Every learned result carries `model_id`, `model_sha256`, `runtime`, `providers` and the licence id of the weights (see `MODEL_ADAPTER_ARCHITECTURE.md`) |

## 2. ImageBuffer and load record

Exists on mvp-a as `LoadedImage`, with fields `bgr`, `source_format`, `source_mode`,
`original_size`, `exif_orientation`, `orientation_applied`, `icc_profile_present`,
`icc_profile_description`, `converted_to_srgb`, `n_frames` and `warnings`. Proposed additive
fields (minor bump):

| Field | Type | Purpose |
|---|---|---|
| `source_sha256` | str | provenance; lets evidence refer to an input without storing it |
| `bytes_read` | int | resource accounting |
| `metadata_present` | frozenset[str] | e.g. `{"exif","gps","xmp","iptc","icc","maker_notes"}`, reported, never returned raw by default |
| `gps_present` | bool | privacy flag (§SECURITY 6) |
| `decode_ms` | float | benchmark evidence |
| `colour_space` | `"srgb"` | explicit; other spaces later |
| `bit_depth_source` | int | 8/16/32 before reduction |

Raw EXIF/XMP is **not** part of the contract. A separate `read_metadata(source, allow=...)`
(proposed) returns an allow-listed subset; GPS only with `allow_gps=True`.

## 3. Measurement, Verdict, Finding

- `Verdict` = `pass | fail | not_measured` (exists on mvp-a). Aggregation `worst()`:
  FAIL > NOT_MEASURED > PASS (exists).
- `Finding` (exists on mvp-a in `context`, with stable codes) — proposal: codes are a
  registry `aiimagekit.core.codes` with the form `<group>.<subject>.<condition>` (e.g.
  `quality.blur.too_blurred`), each documented once; tests forbid unregistered codes.
- Proposal: an optional `confidence` in [0, 1] **only** where the method defines one
  (model scores, RANSAC inlier ratio); never invented for classical thresholds.

## 4. Errors

Exists on mvp-a: `AIImageKitError` ← `ImageLoadError` ← `UnsupportedFormatError`,
`ImageTooLargeError`; `InvalidImageError`; `InvalidParameterError(AIImageKitError, ValueError)`;
`DetectionError`.

Proposed (additive), from the AIDatasetKit R3-B error-contract lessons (inconsistent limit
field names, builtin errors leaking at the boundary, errors not surviving pickle):

| Class | Code prefix | Fields |
|---|---|---|
| `ResourceLimitError(AIImageKitError)` (new base; `ImageTooLargeError` re-parented under it) | `limit.*` | `limit_name`, `limit_value`, `observed_value`, `unit` (one naming, everywhere) |
| `DeadlineExceededError(ResourceLimitError)` | `limit.deadline` | as above, in ms |
| `MissingDependencyError(AIImageKitError, ImportError)` | `dependency.missing` | `extra`, `package` |
| `ModelError` ← `ModelNotInstalledError`, `ModelIntegrityError` (checksum), `ModelLicenceError` (licence not accepted), `ModelRuntimeError` | `model.*` | `model_id`, `expected_sha256`, `observed_sha256` |
| `InternalError(AIImageKitError)` | `internal` | safe public message; cause chained |

Rules: every class has a class-level `code`; every public function converts third-party
exceptions at its boundary (`raise … from exc`); errors survive a pickle round-trip (needed
for process workers); messages never contain file paths beyond the base name, pixel data or
metadata values (privacy). A public-API fuzz test asserts that only `AIImageKitError`
subclasses escape.

## 5. Physical measurement result (proposal)

```
PhysicalMeasurement(
  quantity="length", value=412.3, unit="mm",
  uncertainty=Uncertainty(std=1.8, coverage_k=2, method="propagated: reprojection RMS + marker size tolerance"),
  assumptions=("planar target", "marker side 50.0 mm ± 0.2 mm", "no lens distortion model"),
  calibration_ref="plane_pose:sha256…", verdict=…)
```
Scientific basis: homography/plane pose [S-HZ], camera calibration [S-ZHANG00]; uncertainty
reporting after the GUM approach (JCGM 100:2008) [S-GUM]. A measurement without stated
assumptions is not emitted.

## 6. OCR result (proposal, for gate G-OCR)

```
OCRResult(schema=("aiimagekit.ocr", "1.0"),
  lines=[OCRLine(polygon, text_logical, text_raw, script, direction, confidence, words=[...])],
  normalisation=("nfc", "tatweel_kept", "digits_as_seen"),
  reading_order=[line indices], engine=ModelRef(...), trust="untrusted_image_content")
```
`text_logical` is logical-order Unicode (never visual order; `07` P-AR-1).

## 7. VisualContext envelope

Exists on mvp-a: schema 1.0.0 with findings, summary and JSON Schema file. Proposed
evolution (minor bumps), aligned with AIDatasetKit's analytical context (sections with status,
truth kind, limitations, provenance, size budget):

| Section | Status values | Truth kind |
|---|---|---|
| `load` | present / failed | observed_fact |
| `quality` | present / absent / not_measured | measured_statistic |
| `geometry` | … | estimated (with residuals) |
| `color` | … | measured (with ΔE evidence) |
| `text` (OCR) | … | model_output + `trust: untrusted_image_content` |
| `objects` / `regions` | … | model_output (score, model ref) |
| `limitations` | always present | statement |
| `provenance` | always present | `package_version`, `schema_version`, dependency versions, `external_calls: false`, `models: [...]` |

Size budget: 256 KiB per context by default (AIDatasetKit uses the same order); lists are
truncated with an explicit `truncated: n` marker. Assembly never recomputes.

## 8. Citations

`[S-HZ]`, `[S-ZHANG00]`, `[S-GUM]` are defined in `docs/research/01_SCIENTIFIC_FOUNDATIONS.md` §9.
