# Changelog

## Unreleased

Added (guidance and capabilities, plan phases I4 and I5, D-065..D-069)
- `aiimagekit.guidance`: `Guidance(summary, caveats, next_steps)` (the shape of the sister
  tabular library's block) and one wording table `WORDING` keyed by every emitted code
  (18 finding codes, 47 `dataset.*` / `qa.*` / `records.*` caveat codes, advice and summary
  entries). `caveats()` / `next_steps()`, `FINDING_CODES` and `LIMIT_CODES` read from it.
- `guidance()` on `VisualContext`, `DatasetIndex`, `DatasetQA` and `ImageRecords`, and a
  `guidance` object in their JSON: schemas `aiimagekit.visual_context` 1.6.0,
  `aiimagekit.dataset_index` 1.1.0, `aiimagekit.dataset_qa` 1.1.0, `aiimagekit.records`
  1.1.0 (MINOR: the key is optional in the JSON Schemas, older payloads stay valid).
- `aiimagekit.capabilities`: machine-readable registry of 12 operations
  (`image.load`, `.analyze`, `.quality`, `.features`, `.evaluate`, `.evaluate_folder`,
  `.clean_copy`, `image.dataset.index`, `.check`, `.records.build`, `.records.read`,
  `.records.write`) built from the code: input JSON Schema, output schema id and version,
  limits with defaults, code families, error codes, side effects, gate and reason, privacy
  notes, preconditions, example; `available()` via `find_spec`; `export_tools` in three
  vendor-neutral shapes; `validate_arguments`; `call` with `$step` chaining and approval
  for gated operations. Schema `aiimagekit.capability/1`, `docs/capability.schema.json`.
- `ApprovalRequiredError` (code `capability.approval_required`).
- `ImageResult.to_dict()`, `ImageRecords.to_dict()`; docstrings for `evaluate_image` and
  `evaluate_folder`.
- `tools/capabilities.py`: prints the registry or the tool definitions as JSON.

Changed
- Finding codes, caveats and next steps take their words from `aiimagekit.guidance`; the
  caveat messages are unchanged, the records next steps now follow the caveat order.
- The CI `interop` job also runs the capability tests (pyarrow installed).

Added (image features and records, plan phase I3, D-059..D-064)
- `aiimagekit.features`: classical image features with a fixed length and stable names
  `feat.<family>.<name>` (numpy + OpenCV, no new dependency): `color` (CIELAB statistics,
  L* and hue histograms, 24), `texture` (uniform LBP, 10), `edges` (gradient magnitude,
  edge density, orientation histogram, 10), `hog` (OpenCV HOG on 64 x 64, 144), `size`
  (log2 width/height/aspect, 3, opt-in); `extract_features`, `feature_vector`,
  `feature_names`, `FEATURE_FAMILIES`.
- `check_dataset(on_decoded=hook)`: per decoded image hook (read-only pixels) for a single
  decode pass; `FeatureCollector` collects features through it.
- `aiimagekit.dataset.build_records(index, qa, features=, include_quality_as_features=,
  root=, load_limits=)`: one row per usable image with `image_id`, `relpath`, `label`,
  `split`, `group_id`, features and QA/meta columns (`leak`, `label_conflict` flags);
  refuses a QA built on another index. `ImageRecords`: roles, `feature_matrix`,
  `caveats`, `next_steps`, `summary`, `write(folder, parquet=)`; `read_records`.
- Schema `aiimagekit.records` 1.0.0: `records.csv` + sidecar `schema.json` (producer, index
  fingerprint, rows, CSV SHA-256 and dialect, per-column role from the closed set `id, path,
  target, group, split, feature, qa, meta`, dtype, family, normalisation);
  `docs/records.schema.json`, `validate_records_schema`. Parquet only if `pyarrow` is
  installed.
- `tools/build_records.py`: index, check and records in one command (source checkout).
- CI job `interop`: records and features tests with pandas, scikit-learn and pyarrow.

Changed
- **Behaviour change:** `DatasetIndex.to_csv` escapes text cells that start with `=`, `+`,
  `-`, `@`, tab, carriage return or `'` with a leading `'` (formula injection, D-063).

Added (dataset check, plan phase I2, D-054..D-058)
- `aiimagekit.dataset.check_dataset(index, root, hamming_threshold=, quality=,
  quality_thresholds=, limits=, load_limits=)`: decodes every distinct usable image of a
  `DatasetIndex` once (SHA-256 re-checked, `load_image` limits), statuses such as
  `decode_failed`/`changed` instead of exceptions; 64-bit DCT perceptual hash
  (`perceptual_hash`, `hamming`); near-duplicate clusters by multi-index Hamming search with
  a comparison cap; `cluster_id` / `group_id` per image (stable: smallest member id; manifest
  groups join `group_id`); leaks between splits and label conflicts with link kinds, counts
  and examples; per-label counts, sizes, aspects, formats, modes and quality numbers;
  `QALimits`.
- `DatasetQA`: `summary`, `caveats`, `next_steps`, `balance`, `clusters`, `groups`,
  `group_ids(index)`, `to_dict`/`to_json`/`to_jsonl`/`from_jsonl`; schema
  `aiimagekit.dataset_qa` 1.0.0 (`docs/dataset_qa.schema.json`, `validate_qa`);
  `index_fingerprint(index)`.
- `tools/check_dataset.py`: command-line wrapper (source checkout).
- The index's last next step now points to `check_dataset`.

Added (dataset index, plan phase I1, D-049..D-053)
- `aiimagekit.dataset.index_dataset(root, labels=, manifest=, splits=, follow_symlinks=,
  extensions=, read_headers=, limits=, load_limits=)`: walks a folder of images into a
  `DatasetIndex`, one `ImageRecord` per file with a SHA-256 `image_id`, relpath, bytes,
  format, header width/height/mode/channels, label, split, group and status. Labels and
  splits from class folders, split folders (`train`/`val`/`test` and aliases) or a CSV/JSONL
  manifest; `auto` reports the layout and why (`layout_reasons`).
- Safe walk: symbolic links skipped (or refused outside the root), hidden entries skipped,
  `IndexLimits` caps with `truncated`; the loader's sniffing, allow-list and pixel limits
  decide each file's status; problems are listed with stable codes and never raised.
- `DatasetIndex`: counts, `duplicates()`, `caveats()`, `next_steps()`, `summary()`,
  `to_dict`/`to_json`, `to_records`, `to_jsonl`/`from_jsonl`, `to_csv`. Schema
  `aiimagekit.dataset_index` 1.0.0 (`docs/dataset_index.schema.json`, `validate_index`).
- `tools/index_dataset.py`: command-line wrapper (source checkout).
- `import aiimagekit` does not import the new subpackage.

Added (batch 2: blur in a region, D-044)
- `assess_blur(region=)`, `assess_quality(blur_region=)`, `AnalysisConfig.blur_region` and
  `AnalysisConfig.blur_on_markers`: measure blur only where there is sharp content by design
  (markers) or where it matters. `QualityThresholds.blur_min_detail_fraction` (opt-in, 0 =
  off): too little texture gives `not_measured` instead of a blurred score.
- VisualContext schema 1.4.0 -> 1.5.0 (additive: `quality.blur.region`).

Changed (batch 2: ArUco detection, D-045)
- `MarkerDetectorSettings` exposes the ArUco detector parameters (`detect_markers(settings=)`,
  `AnalysisConfig.marker_detector`; any OpenCV parameter through `extra`).
- **Behaviour change:** default `min_marker_distance_rate` 0.08 (OpenCV's 0.125 dropped
  markers on OpenCV 4.12/4.13 that 4.10 found); an id detected twice keeps its largest
  detection.

Changed (batch 2: plane pose, D-046)
- **Behaviour change:** the pose inlier threshold is relative to the marker size
  (`max(3 px, 5 % of the median marker side)`) unless `ransac_px` is given; a minority RANSAC
  model gives way to the least-squares fit on all corners when that keeps more corners.
- `PlanePose` and `geometry.plane_pose` report `reprojection_rms_all_px`,
  `reprojection_max_all_px`, `inlier_fraction` and `ransac_px`; new WARNING finding
  `geometry.pose_inconsistent`.

Added (batch 2: plane-coordinate regions, D-047)
- `PlaneRegion` (`aiimagekit.geometry`): regions in the marker layout's units for
  `white_reference`, `regions`, `glare_region`, `glare_exclude` and `blur_region`, placed
  through the plane pose; new WARNING finding `geometry.region_unmapped` when no pose is
  found (those regions are then not measured; colour region entries are `null`).

Documentation (batch 2)
- `tools/benchmark_analyze.py`: reproducible timing of `analyze` on generated 12 MP (or any
  size) images, from an array or JPEG bytes, with the environment printed. The informal
  "~0.34 s per 12 MP" figure is withdrawn and replaced by measured numbers (limitations L12):
  0.50 s quality only from an array, 1.56 s from JPEG, 7.7-10.7 s with white balance (AIK-11).

Fixed (batch 2)
- `quality.motion_blur` was raised for blurred directional textures (lines, stripes). It now
  needs detail left along the blurred direction (`BlurReport.motion_likely`, D-048); the
  per-direction scores are reported (`quality.blur.directions`).
- `assess_blur`, `reblur_directions`, `reblur_score`, `laplacian_variance`,
  `immerkaer_sigma` and `assess_noise` accept a uint8 BGR image like the other checks
  (converted to luma with `to_gray`); `aiimagekit.core.as_gray`. Before, a colour image
  raised a bare error (AIK-8).

Documentation
- `docs/INTEGRATION.md`: install with `git+https://github.com/mohammed0115/AIImageKit.git@<tag-or-sha>`
  (was `git+ssh`, which needs a key in CI and containers); pip and uv need `git` in Docker
  build stages (`python:3.12-slim` lacks it). User guide install note updated.
- Test fix: the EXIF fixture now builds its sub-IFD as a dict, which Pillow 11.0 serialises
  (part of the dependency-floor job, D-038).

Added (clean copies without metadata, D-042)
- `save_clean(source, dest)` and `strip_metadata(source) -> bytes` (`aiimagekit` and
  `aiimagekit.io`): write an upright copy that keeps the colour profile and drops EXIF
  (GPS, device, date, owner, serial numbers, maker notes), XMP, IPTC, comments and PNG text,
  i.e. every kind in `IDENTIFYING_METADATA`. JPEG, PNG, WebP (lossless) or TIFF; the source
  goes through the loader's limits. `CleanImage` records what was done.

Fixed (ISO-BMFF sniffing and HEIF/AVIF refusal, D-041)
- `sniff_format` named every non-AVIF ISO-BMFF file "HEIF". HEIF is now reported only for
  still-image brands (heic, heix, hevc, hevx, heim, heis, hevm, hevs, mif1, msf1; major or
  compatible), AVIF for avif/avis; MP4, QuickTime, 3GP, camera raw and other `ftyp` files are
  unrecognised. The loader sniffs 512 bytes (was 64) so long brand lists are read.
- **Behaviour change:** HEIF and AVIF are refused by `load_image` even when a decoder plugin
  is registered (`pillow_heif.register_heif_opener()`, Pillow's AVIF plugin), and
  `LoadLimits(allowed_formats=...)` containing either raises `InvalidParameterError`
  (`aiimagekit.core.UNSUPPORTED_FORMATS`). Decode such files yourself and pass the array.

Changed (glare on light, matte subjects, D-039)
- **Behaviour change:** a bright colourless region counts as glare only if it contains a
  near-clipped core pixel (`GlareThresholds.min_core_value`, default 250). A correctly
  exposed white or light-grey matte subject no longer fails `quality.glare` (reported by a
  downstream consumer: grey squares 200..248 read as ~18 % glare). Every bright pixel
  connected to a core still counts. `min_core_value=None` brings back the previous rule.

Added
- Glare limited to a region: `assess_glare(region=)`, `assess_quality(glare_region=)`,
  `AnalysisConfig.glare_region` (mask or `(x, y, width, height)` in image pixels); the
  fraction is relative to the region, an empty region is `not_measured`.
- `analyze` leaves the white reference and the detected markers with their quiet zone out
  of the glare check (D-043; `exclude_known_from_glare=True` by default,
  `marker_glare_margin` 1.5) and accepts an explicit `AnalysisConfig.glare_exclude`.
  **Behaviour change:** scenes with markers or a white reference can now pass glare where
  they failed; `quality.glare.region` is then `true`.
- `GlareReport.checked_px` and `.region`; VisualContext schema 1.3.0 -> 1.4.0 (additive:
  `quality.glare.checked_px`, `quality.glare.region`).
- `aiimagekit.core.Region` and `region_mask` (moved from `aiimagekit.color.measure`, which
  still re-exports `Region`).

Fixed (threshold validation, D-040)
- `QualityThresholds` now refuses out-of-range values when it is built instead of failing
  inside `analyze`: `max_blur_score` must be in (0, 1], `max_noise_sigma` finite and > 0,
  `blur_reblur_sigma` in [0.5, 5]; NaN is refused. `max_blur_score=1.0` (and
  `assess_blur(max_score=1.0)`, refused before) is accepted and turns the blur verdict off.

Changed (dependencies, D-038)
- OpenCV range widened to `opencv-python-headless>=4.12.0.88,<4.14` (was `<4.13`). The
  4.12 wheels declare `numpy<2.3`, which capped consumers; 4.13.0.92 has no numpy upper
  bound. The CVE-2025-53644 floor is unchanged. The full suite passes on OpenCV 4.13.0.92
  with numpy 2.5 and on the floor (OpenCV 4.12.0.88, numpy 2.0, Pillow 11); CI now runs a
  dependency-floor job next to the newest-release matrix.
- Three `ndarray.min()` / `.max()` calls replaced by `np.min` / `np.max` (type-checks on the
  numpy 2.5 stubs; no behaviour change).

Added (enhancement, D-037)
- `aiimagekit.enhance`, a new subpackage for display / downstream use. Deterministic
  (byte-identical output for the same input and options, independent of the OpenCV thread
  count), never modifies the input, uint8 BGR in and out (gray expanded, 4-channel refused).
  - `denoise(image, method="nl_means" | "bilateral" | "gaussian", strength=None)`: non-local
    means (patch 7, search 21, `h` = measured noise sigma clamped to 3-20), bilateral
    (colour sigma = 3 x noise sigma clamped to 10-75, spatial sigma 3), Gaussian (sigma 1 px).
  - `correct_exposure(image, method="gamma_auto" | "clahe" | "stretch")`: gamma solved so the
    mean luma reaches `target_mean` 118 (left alone within `tolerance` 20, gamma clamped to
    0.25-4); CLAHE on L* (`clip_limit` 2, `tile_grid` 8); luma percentile stretch 1-99 with
    per-pixel channel scaling (hue kept).
  - `enhance(image, white_balance=None, denoise=True, exposure=True)`: fixed order white
    balance -> denoise -> exposure, every step recorded (`EnhanceStep`); an unreliable
    white-balance estimate is recorded, not applied, unless forced.
  - `EnhanceResult` (`image`, `steps`, `before`/`after` `ImageStats` from the library's noise
    and exposure code, `params`, `note`, `to_dict()`).
- Documentation: user guide section 4.7 "Enhancing images", limitation L18, D-037. Colour
  measurements and quality verdicts belong on the original image; `analyze()` is unchanged
  and never enhances.
- Tests: 119 for the new subpackage (determinism, no mutation, noise reduction with edge
  retention, exposure towards target, hue preservation, invalid options, pipeline order).

Fixed (verdict follows finding severities, D-036)
- A noise-only image had top-level and quality verdict `fail` although its only finding,
  `quality.noise`, is a warning. Checks whose failure is a WARNING finding are now advisory:
  noise, the white reference and chart-free white balance keep their own `fail` verdict but
  no longer make the quality, colour or top-level verdict `fail`. `not_measured` still
  propagates (a flat image stays `not_measured`). A top-level `fail` now always comes with
  an ERROR finding. The `Verdict` enum is unchanged.

Added
- `quality.warnings` and `color.warnings` in the VisualContext: advisory checks that failed.
  `QualityReport.warnings()`, `aiimagekit.quality.ADVISORY_CHECKS`,
  `aiimagekit.core.advisory()`. `quality.failing` keeps its meaning (every check that did not
  pass, advisory ones included).
- `ERROR_CODES` is exported from the top-level package (`aiimagekit.ERROR_CODES`).
- Tests: noise only, blur only, blur and noise, flat image, white-reference failure, and the
  top-level error registry.

Changed
- VisualContext schema 1.2.0 -> 1.3.0 (additive): `quality.warnings`, `color.warnings`;
  `docs/visual_context.schema.json` regenerated. Payloads that relied on a warning-only check
  turning `verdict` into `fail` must read `quality.warnings` / `color.warnings` or the
  findings instead.

Added (W2: chart-free colour, OD-B)
- `color.estimate_illuminant(image, method, region)`: grey-world, white-patch (robust
  percentile), shades-of-grey (Minkowski p), first-order grey-edge; unit linear-RGB light with
  measurements (clipped fraction, chromaticity spread, edge fraction), verdict and warnings.
  Single-colour scenes are flagged; black, clipped or channel-less scenes refused.
  `estimate_all`, `method_spread_deg`.
- `color.white_balance(image, reference_region=None, method=..., adaptation=...)`: neutral
  reference surface or illuminant estimate; von Kries (diagonal) or Bradford to D65 in linear
  sRGB, luminance kept; cast (L*, a*, b*, C*) before/after, residual checks, out-of-gamut
  count; uint8 and uint16 BGR; `apply_correction`, `correction_matrix`.
- Angular error metrics: `angular_error_deg` (recovery), `reproduction_angular_error_deg`
  (Finlayson and Zakizadeh 2014), `angular_error_stats` (mean, median, trimean, best/worst 25 %).
- `AnalysisConfig.white_balance` (`WhiteBalanceSettings`): optional `color.white_balance`
  section with per-method estimates and their spread, optional region measurement after
  white balance; findings `color.white_balance_unreliable`, `color.cast_estimated`.
- Every chart-free result is labelled relative (`ACCURACY_NOTE`); `color.accuracy` is
  `chart`, `relative` or `uncorrected`.
- `color.convert.RGB_TO_XYZ`, `XYZ_TO_RGB`.
- 76 tests: scenes rendered under known lights (diagonal and a hand-computed Bradford D65 -> A).

Changed
- VisualContext schema 1.1.0 -> 1.2.0 (additive): `color.white_balance`, `color.accuracy`,
  `regions.*.white_balanced`, two finding codes.
- Blur score (RVI-001, D-034): Gaussian re-blur at sigma 0.7 px replaces the 9-tap box; the
  re-blur is rounded back to the input grey levels; the score is normalised so an ideal step
  scores 0; direction and anisotropy come from a coarse re-blur (sigma 2.5 px). API:
  `reblur_directions`, `reblur_score` and `assess_blur` take `sigma` (float) instead of
  `kernel`; `assess_blur` also takes `direction_sigma`; `QualityThresholds.blur_kernel` is
  now `blur_reblur_sigma`; `reblur_score` returns None for a flat image. Default
  `max_blur_score` 0.45 -> 0.5. New module constants `DEFAULT_REBLUR_SIGMA`,
  `DIRECTION_SIGMA`, `FLAT_RANGE`, `DETAIL_STEP`, `DETAIL_MIN_PIXELS`, `DETAIL_MIN_FRACTION`,
  `DIRECTION_MIN_SHARE`.
- A flat image (0.1-99.9 % grey range under 3 levels) is blur `not_measured` (was FAIL with
  score 1.0); an image with structure but no neighbour step of 4 grey levels scores 1.0.

Fixed
- Blur verdict was not monotone in blur strength (RVI-001): on 4-px diagonal stripes the
  score was 0.13 sharp, 0.70 at Gaussian sigma 0.4, then fell to 0.11 at sigma 6, so heavy
  blur passed and mild blur failed. Causes: the box re-blur's nulls and sign flips wipe out
  a blurred pattern whose period is near the box length; float re-blur against an 8-bit
  image turns quantisation steps into "detail"; near-structureless directions (border
  residue) were measured. Now: sharp 0.01, sigma >= 0.8 fails, sigma >= 3 scores 1.0.
  30 new tests (`tests/test_blur_monotonic.py`): verdict monotone over sigma 0-8 on nine
  textures at two contrasts, review repro as regression, analytic sinusoid scores.
- EXIF orientation on TIFF: Pillow's TIFF decoder rotates during `load()`; the loader reported
  orientation 1, a rotated `original_size`, and ignored `apply_exif_orientation=False`. All 8
  tags are now pixel-exact on PNG, JPEG, TIFF and WebP (AII-DEF-006, D-019).
- `LoadedImage.rgb` is typed `RGBImage` (new alias in `aiimagekit.core`), not `BGRImage`
  (AII-DEF-004, D-023).

Added
- `LoadLimits.max_frames` (default 64): multi-frame files beyond it are refused with
  `ImageTooLargeError(limit_name="max_frames")`; TIFF/GIF counting stops at the limit instead of
  walking every page. `LoadedImage.frame_index` (always 0: the first frame is analysed)
  (AII-DEF-002, IO-09, D-020).
- Metadata presence for privacy: `LoadedImage.metadata_present` (kinds from `METADATA_KINDS`),
  `gps_present`, `identifying_metadata`; values (coordinates, serials, names) are never read
  into any output. New INFO finding `input.identifying_metadata` (AII-DEF-003, IO-07, D-021).
- Error contract: class-level `code` on every exception, `ERROR_CODES` registry,
  `ResourceLimitError` with `limit_name`/`limit_value`/`observed_value`/`unit`;
  `ImageTooLargeError` is now also a `ResourceLimitError`; errors survive pickle (CORE-01, D-022).
- Layering test for subpackage imports (CORE-04, D-024).

Changed
- VisualContext schema 1.0.0 -> 1.1.0 (additive): new finding code; `image.source` gains
  `frame_index`, `metadata_present`, `gps_present`.
- Docs: `docs/DECISION_LOG.md` and `docs/CAPABILITY_MATRIX.md` state that they are the
  code-level source on this branch and point to the research branch registers (AII-DEF-005).

Security
- OpenCV floor raised to `opencv-python-headless>=4.12.0.88,<4.13` (was `==4.10.0.84`): fixes
  CVE-2025-53644 (AII-DEF-001, D-018). Geometry tests green on 4.12.0.88.
- OpenCV 4.12.0.88 requires numpy <2.3; the package now type-checks (mypy strict) on numpy 2.2
  as well (explicit `NDArray` annotations instead of bare `np.ndarray`).

## 0.1.0a1 - 2026-12-04 (MVP-A, not released)

Added
- `core`: exception tree, `LoadLimits`, `Verdict`/`Measurement`/`worst`, array validation.
- `io.load_image`: allow-list, byte/dimension/pixel limits, decompression-bomb guard, EXIF
  orientation, ICC -> sRGB, 16-bit/alpha/multi-frame handling, `LoadedImage` record.
- `quality`: re-blur blur score with direction and anisotropy, Laplacian variance, exposure
  status, glare regions, Immerkaer noise; `assess_quality` with `QualityThresholds`.
- `geometry`: homography fit/apply/local scale, `camera_homography`, ArUco detection, plane pose
  from a `MarkerLayout`, quadrilateral detection, rectification.
- `color`: sRGB/Lab conversions, CIEDE2000 and CIE76, `ColorChart`, chart sampling,
  diagonal/matrix/affine correction with dE before/after and leave-one-out, region colour,
  white-reference check.
- `context`: `VisualContext` schema 1.0.0, finding codes, `JSON_SCHEMA`, `validate_context`.
- `analyze()` facade and `AnalysisConfig`; `evaluate` real-photo harness and
  `tools/evaluate_folder.py`.
- 152 tests with synthetic and published-data oracles.
