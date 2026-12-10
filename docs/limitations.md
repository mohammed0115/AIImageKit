# Known limitations (MVP-A, W1 hardening, W2 chart-free colour, enhancement, dataset index and check)

L0. **No real-photo evidence.** Every number in this repository comes from synthetic images.
Default thresholds are provisional until they are calibrated on real photos with human expectations.

L1. **Blur is content-dependent; noise reads as detail.** The re-blur score (D-034) judges
the finest detail present, so it cannot tell a smooth subject from a blurred one:
- Content without detail finer than about 7 px period reads as blurred, sharp or not: a
  smooth ramp, plain board, sky or wall scores 1.0. A pure sinusoid of period P scores
  `(H - w0) / (1 - w0)` (analytic, tested), at most `cos(2 pi / P)`: 0.45 for P = 6,
  0.68 for P = 8, 0.91 for P = 16.
- The converse limit: a blurred pattern that is left as a near-pure sinusoid of period
  <= 6 px can never score above 0.5, so it passes. Measured: a 3-px checkerboard fails at
  Gaussian sigma 0.75 (0.51), passes at sigma 1-1.75 (0.38-0.46), fails again from sigma
  2-2.25 and is flat (not_measured) or 1.0 beyond. No re-blur scale avoids this; real
  scenes are rarely one pure frequency.
- Sensor noise counts as detail: a 1/f texture blurred with sigma 3 scores 1.0, with
  added Gaussian noise sigma 1 / 2 / 4 grey levels 0.68 / 0.16 / 0.0 (passes). Check
  `noise.sigma` alongside blur on noisy images.
- Mild blur fails earlier on hard-edged synthetic content (checkerboards, block textures:
  sigma 0.75) than on noise or 1/f texture (sigma 1.0-1.5); sigma >= 1.5 fails on every
  tested texture (nine textures, full and 30 % contrast, sigma 0-8). Heavy blur no longer
  saturates or falls back: the score rises to 1.0, and a flat image is `not_measured`.
- 8-bit floor: an image with structure but fewer than ``max(32, 1e-4 * pixels)`` neighbour
  steps of >= 4 grey levels scores 1.0; very low-contrast sharp detail (steps under 4
  levels) is therefore called blurred.
- Smooth shading counts against sharpness: a plain surface with strong smooth shading and
  only a few sharp edges (for example markers) scores 0.44 in a synthetic test, because the
  shading's 1-2-level steps survive any re-blur. Measure blur where the sharp content is
  (`blur_region`, `blur_on_markers`, D-044), or use `blur_min_detail_fraction` to get
  `not_measured` on textureless images (heavily blurred photos then become `not_measured`
  too).
Use the blur verdict on textured subjects, compare frames of the same subject, or tune
`max_blur_score` / `blur_reblur_sigma` per use. Earlier text claimed the old 9-tap score
saturated near 0.5-0.6 under long blur; that was false (it fell to ~0.1, RVI-001).

L2. **Blur directions** are sampled at 0/45/90/135 degrees only; the reported direction is the
nearest of these. `quality.motion_blur` (D-048) is a heuristic: a directional texture blurred
by defocus is not called motion when it has no detail along its lines (fine score >= 0.95),
but a texture with some detail along its lines can still be called motion, and very long
motion over sparse detail can be missed. One image cannot always separate the two.

L3. **Glare = bright, colourless and clipped somewhere.** A connected region of pixels with a
channel >= 240 and saturation <= 0.12 counts as glare only if it contains a near-clipped core
(a channel >= 250, D-039). A correctly exposed white or light-grey matte surface is therefore
no longer glare, but:
- a white surface that is itself clipped (overexposed, >= 250) is still counted, together
  with every bright pixel connected to it; the exposure check flags the same pixels;
- a real highlight that the camera did not clip (strong exposure compensation, HDR tone
  mapping) is missed; set `min_core_value=None` for the old rule (every bright colourless
  pixel) or lower it;
- the cue is brightness only: there is no polarisation, multi-view or local-contrast test,
  so a highlight and a clipped white patch cannot be told apart.
`analyze` leaves the white reference and the detected markers (scaled by 1.5 to cover their
quiet zone) out of glare (D-043); other white parts of a target, such as a printed frame, are
not known to the library and must be passed in `glare_exclude`.
For white subjects: limit the check to the surface of interest, or leave the subject out
(`AnalysisConfig.glare_region`, a mask or rectangle), or raise `GlareThresholds.min_value`
(user guide 4.2).

L4. **Noise** estimates include texture energy that survives the Immerkaer operator; on busy
textures sigma is overestimated (edge exclusion removes only the strongest 10 % gradients).
Measured noise is per 8-bit grey level on a full-resolution centre crop (default 1024 px).

L4b. **Advisory checks do not fail the verdict (D-036).** Noise, the white reference and
chart-free white balance report a failure as a `warning` finding; their own verdict says
`fail`, but section and top-level verdicts ignore it (they are listed in `quality.warnings` /
`color.warnings`). A very noisy photo is therefore `pass` unless blur, exposure or glare fail,
and noise can also hide blur (L1): check `quality.warnings` and `noise.sigma` when noise
matters for your use, or treat `quality.noise` as a retake reason in your application.
Before schema 1.3.0 any check that did not pass made the verdict `fail`.

L5. **Geometry has no lens-distortion model.** Wide-angle phone lenses bend straight lines;
homographies then fit with larger residuals and rectified images are slightly curved. A
`reprojection_rms_px` above ~1 px is a sign of this (or of bad detections). The inlier
threshold is relative to the marker size (5 % of the median side, at least 3 px, D-046);
`reprojection_rms_all_px` is the error over every corner, and `geometry.pose_inconsistent`
(warning) is raised when fewer than half the corners are inliers or that RMS exceeds the
threshold. Moderate distortion that stays inside the threshold is not flagged.

L6. **Few markers extrapolate.** With 2 markers on one side of a plane, the far side was
2.1 px off in tests; `geometry.pose_extrapolated` is emitted below 3 markers.

L7. **Colour chart reference values are inputs.** AIImageKit ships no vendor chart data (e.g.
X-Rite ColorChecker Lab values): the reference Lab per patch must come from the chart's
datasheet or a spectrophotometer measurement. The synthetic chart in tests is not a real chart.
Chart correction is optional: there is no physical chart in current use (OD-B), and the default
`analyze` path never needs one. Chart-free white balance is the default colour path (L15).

L8. **Colour is display-referred sRGB.** Images are converted to sRGB (via ICC when present)
and corrected in linear sRGB. Camera raw / scene-referred workflows, illuminant metamerism and
fluorescent surfaces are out of scope; a 3x3 correction cannot fix non-linear tone curves
applied by phone cameras outside the chart's range.

L9. **Quadrilateral detection** expects one dominant object contrasting with its background,
fully inside the frame (objects touching the border are ignored).

L10. **Formats.** HEIC/HEIF and AVIF (common on iPhones) are refused by `load_image`, even
when a Pillow plugin that decodes them is registered, and cannot be put in
`LoadLimits.allowed_formats` (D-041); a caller who decodes them must pass the upright sRGB
array itself. Only still-image `ftyp` brands are named HEIF/AVIF; other ISO-BMFF files (MP4,
QuickTime, 3GP, camera raw) are "unrecognised". Alpha is dropped, not composited. Only the first frame (index 0) of multi-frame files is
decoded and analysed; files with more than `LoadLimits.max_frames` (default 64) frames are
refused. The frame limit is not a time limit: there are no cooperative deadlines yet (CORE-03).

L11. **Validator** `validate_context` checks structure and enums, not every nested type; use a
full JSON Schema validator with `docs/visual_context.schema.json` if stricter checks are needed.

L12. **Performance** (re-measured with `tools/benchmark_analyze.py`, AIK-11). The earlier
"~0.34 s per 12 MP" figure was informal and did not reproduce for a downstream consumer;
it is withdrawn. On a shared 4-core x86_64 laptop CPU (load average ~5 from other work,
Python 3.12, numpy 2.5, OpenCV 4.13, Pillow 13), 12 MP generated texture, median of 3-5 runs:
- quality only, array input: 0.50 s with 4 OpenCV threads, 0.78 s with 1 thread;
- quality only, JPEG q90 bytes (decode, EXIF, ICC included): 1.56 s;
- with chart-free white balance (`WhiteBalanceSettings()`, all methods compared, correction
  at full resolution): 7.7 s from an array, 10.7 s from JPEG. White balance dominates; use
  it only where needed.
Numbers depend on the CPU, the thread count and the load; run the script on your own
hardware. Marker detection, quads and chart calibration add work and are not in these figures.

L13. **Metadata presence is tag-based.** `metadata_present` reports kinds from known EXIF tags,
the GPS IFD pointer, XMP/IPTC/comment blocks in their standard containers (JPEG APP1/APP13/COM,
PNG text chunks, TIFF tags 700/33723, WebP XMP) and ICC. Vendor-specific blocks outside these
containers, and identifying content inside pixels (faces, plates, text), are not detected. The
library reports metadata; `save_clean` / `strip_metadata` (D-042) write a copy without any of
it by re-encoding the decoded pixels, so blocks the library does not recognise are dropped as
well. The copy is 8-bit RGB, alpha dropped, first frame only, and a JPEG copy loses one more
compression generation; pixel content (faces, plates, text) is not touched.

L14. **Pillow's own bomb guard** can refuse a header before the library's `max_pixels` check;
the error then carries `limit_name="decoder_max_pixels"` (Pillow's `MAX_IMAGE_PIXELS`) and no
observed value.

L15. **Chart-free colour is relative, never absolute.** `estimate_illuminant`, `white_balance`
and `AnalysisConfig.white_balance` estimate the colour of the *light* and neutralise it. Every
result carries `accuracy` = "relative" (`ACCURACY_NOTE`); `color.accuracy` in the context says
`chart`, `relative` or `uncorrected`. Without a chart:
- a reference surface is assumed truly neutral: off-white paper (optical brighteners, cream
  stock), tinted walls or a grey card under mixed light give a wrong light, and the library
  cannot tell. Its clipping and uniformity are checked, its neutrality cannot be;
- the camera's own processing (tone curve, saturation boost, its own white balance) is not
  undone: the correction acts on the decoded sRGB, so colours far from the reference can stay
  off even after a perfect neutralisation;
- one light is assumed for the whole image: mixed light (window + lamp) cannot be removed by
  one 3x3 map.
Measured accuracy is on synthetic scenes only (tests/color_scenes.py): recovery angular error
on scenes that meet each method's assumption, 30 random lights, 8-bit: grey-world mean 0.04 /
max 0.08 deg, white-patch 0.13 / 0.27, shades-of-grey 0.02 / 0.04, grey-edge 0.03 / 0.06
(16-bit: <= 0.001). Under a non-diagonal light (Bradford D65 -> A): grey-world 0.10,
white-patch 2.4, shades-of-grey 2.4, grey-edge 6.9 deg. Published benchmark errors on real
photos (Gehler-Shi, NUS) are several degrees for these methods: expect that order on real
images, not the synthetic numbers.

L16. **Assumption checks are necessary, not sufficient.** A single-colour scene, clipping and
too few edges are detected; a scene that *looks* varied but is dominated by one hue (mostly
green surfaces plus a white patch) passes the per-method checks while grey-world is ~25 deg
off. The only signal for that is disagreement between methods (`method_spread_deg`; in
`analyze`, more than `max_method_spread_deg` = 5 deg makes the estimate `not_measured`). The
spread is also large when the light is far from diagonal and only grey-world is right, so it
can withhold a correct estimate: prefer a marked neutral reference surface whenever possible.
Thresholds (`min_chroma_spread` 0.02, `max_reference_chroma_spread` 0.01, residual C* 1.0,
residual angle 1 deg) are provisional (L0).

L17. **Estimation statistics run on a decimated image** (integer stride down to about
`IlluminantParams.max_pixels`, default 1 MP); grey-edge then sees edges at that scale. The
correction itself is applied at full resolution in 256-row strips. Pixels pushed outside the
sRGB gamut or full scale by the correction are clipped and counted in a warning.

L18. **Enhancement is for display; measure on the original** (`aiimagekit.enhance`, D-037).
Denoising, exposure correction and white balance change exactly what the library measures:
- colour: Lab, region colour, white reference and cast all change (gamma changes saturation;
  CLAHE moves L* and, through 8-bit Lab rounding, hue by up to a few degrees on dark colours;
  white balance changes every colour). Measure colour on the original;
- quality: denoising lowers the noise estimate and smooths fine detail, so a blurred photo
  can look sharper and its blur score changes; exposure correction moves the mean luma,
  clipping fractions and the noise level in the shadows. Judge blur, exposure, noise and
  glare on the original. `analyze()` never enhances; enhancement is an explicit call, and
  every `EnhanceResult.note` repeats this rule.
- denoising cannot tell noise from fine texture: on finely textured content the automatic
  strength (from the noise estimate, which texture inflates, L4) removes some texture, and
  noise whose grain is larger than the 7 x 7 patch survives. Colour noise uncorrelated
  between channels reads lower in the luma-based estimate than it is per channel;
- exposure correction cannot recover clipped highlights or crushed shadows; `gamma_auto`
  only reaches its target within `[min_gamma, max_gamma]` (recorded in the step note);
  `clahe` raises local contrast in well-exposed images too; `stretch` keeps channel ratios
  and lowers its gain where a channel would clip, so very saturated bright pixels are
  stretched less;
- only uint8 input (gray is expanded to BGR, 4-channel input is refused); non-local means is
  slow (about 3.5 s per megapixel on a 4-core CPU) and has no deadline (CORE-03);
- determinism is byte-for-byte for the same OpenCV build (pinned, D-003); a different OpenCV
  build may round differently.

L19. **Dataset index** (`aiimagekit.dataset`, D-049..D-053).
- Headers only: `ok` means an allowed format whose header parses within the load limits.
  A file whose pixel data is truncated or corrupt after a sound header is still `ok`;
  frame counts are not read. `check_dataset` decodes every file (L20).
- Exact duplicates only: `image_id` is the SHA-256 of the file bytes, so a re-saved,
  re-compressed, resized or cropped copy has another id, and the same pixels with different
  metadata (EXIF, ICC) have different ids too.
- Labels come from one folder level (the first below the root or the split folder); deeper
  hierarchies are not turned into labels. Split folders are recognised only when every
  top-level folder holding images is a split name. Multi-label data needs a manifest with
  one label per row (one row per file).
- The caveat thresholds (fewer than 10 images per label, a 10x imbalance) are hints, not
  checks; the index looks at identical files only (near-duplicates, leakage and balance:
  `check_dataset`, L20).
- Manifest paths should be relative. On Windows, an absolute manifest path written with a
  short (8.3) folder name can be reported as outside the root. Upper/lower case in manifest
  paths is not checked against the file system: on case-insensitive systems `A.PNG` and
  `a.png` name the same file.
- Files that change while the walk runs are not detected (no re-check after reading).
- `to_csv` escapes text cells that start with `=`, `+`, `-`, `@`, a tab, a carriage return
  or an apostrophe with a leading apostrophe (D-063), so the CSV shows such names with an
  extra `'`; it is an export for people and spreadsheets, `to_jsonl` stays the lossless
  file. Spreadsheet programs differ: other triggers (for example a cell starting with a
  full-width `＝`) are not escaped.
- Hashing reads every byte of every image once, so the walk is bound by disk speed; no
  timing has been measured yet.

L20. **Dataset check** (`check_dataset`, D-054..D-058).
- Near-duplicates come from a 64-bit DCT perceptual hash of the grey image. It tolerates
  resizing, re-compression and global brightness/contrast changes; it does **not** find
  mirrored, rotated (beyond EXIF orientation, which is applied), heavily cropped or
  re-framed copies, nor colour-only changes on the same structure (it would join a recolored
  copy, which is usually wanted). Very similar but different shots (burst photos, a fixed
  camera) can be joined; that is often what you want for splitting, but it is not proof of
  a copy.
- The default threshold (8 of 64 bits) was chosen on generated scenes only (edits moved the
  hash by at most 6 bits, different scenes were at least 10 apart over 44 850 pairs); it is
  not calibrated on real photos (L0). Clusters are connected components (single linkage):
  a chain of close images joins its two ends even when they are far apart.
- Near-uniform images (thumbnail standard deviation below 2 grey levels) cannot be hashed
  meaningfully; they are joined to other images only by identical bytes.
- Only the first file of each `image_id` is read; the other files with that id are trusted
  to be identical because the index hashed them. A file changed after indexing is
  `changed` (its bytes no longer match), others are not re-hashed.
- Decoding is sequential, in one process, with no deadline; quality checks cost about
  120 ms per 640 x 480 image on a 4-core laptop CPU (measured once, on generated images),
  about 7 ms without them (`quality=False`). The near-duplicate search compared 200 000
  random hashes in about 26 s; real hashes that share blocks cost more, up to
  `QALimits.max_pair_checks`.
- The per-label caveats (size ratio >= 2, a quality check whose failure share differs by
  >= 25 points between labels, a different main format) are hints for a person. Quality
  verdicts use the per-image thresholds of `QualityThresholds`, which are provisional (L0).
- Leak and label-conflict lists stop at `QALimits.max_listed` (the totals stay exact); the
  link counts in the caveat are over the listed leaks.
- Labels are compared as text (NFC): labels that differ only in case or spaces are separate
  labels here (the index caveat `dataset.similar_labels` names them).

L21. **Image features and records** (`aiimagekit.features`, `build_records`, D-059..D-064).
- The features are classical and hand-designed (colour statistics and histograms, local
  binary patterns, gradient orientation, HOG): a baseline that sees colour, texture and edge
  direction, not objects or their parts. On real photos learned embeddings are usually far
  more accurate; they need a pre-trained model (a download) and are not in this version.
  GLCM texture statistics are not included either (no scikit-image dependency).
- Values are computed on a working copy (longer side 256 px; HOG on a 64 x 64 copy that
  ignores the aspect ratio): detail finer than that scale is lost, and texture and edge
  values of a small image that is enlarged are smoother than those of a large one.
  Colour assumes the decoded pixels are sRGB (`load_image` converts with the ICC profile).
- The local binary pattern uses the 3 x 3 square (diagonal neighbours at distance sqrt 2),
  not an interpolated circle; it is not rotation-invariant for arbitrary angles.
- Rounding to 6 decimals and OpenCV's resize/HOG arithmetic make the values byte-identical
  for the same library and OpenCV build; another OpenCV build can differ in the last
  digits. Features from different `settings.features` or library versions are not
  comparable column by column.
- One row per distinct image: when the files of one image carry different labels or splits,
  the row takes its first file's (by relpath) and is flagged `label_conflict` / `leak`.
  Rows without a label are kept (empty target); drop them before training a classifier.
- The `FeatureCollector` keeps all vectors in memory (about 1.5 kB per image with the
  default families: about 300 MB for 200 000 images). Feature extraction is sequential and
  has no deadline (about 21 ms per 640 x 480 image on a 4-core laptop CPU, measured once on
  generated images).
- `include_quality_as_features=True` and the `size` family describe the capture, not the
  content: if they differ by label, a model can score well for the wrong reason. Quality
  numbers are empty where they were not measured (images below 8 x 8 px, or a blur check
  that reports `not_measured`), so those feature cells are empty too.
- The end-to-end training test uses generated stripe patterns that are easy on purpose; it
  proves the contract (roles, groups, parsing), not accuracy on real images (L0).

L22. **Guidance** (`aiimagekit.guidance`, every top-level result, D-065, D-066).
- The words are fixed templates chosen per code; they explain a finding or caveat in
  general terms and can be less specific than the measured values next to them. The
  values, verdicts and codes stay the evidence.
- An empty `caveats` list means none of the known risky cases was detected, not that the
  result is sound for every use. Next steps are suggestions, not decisions.
- English only; no translation layer.
- The block is derived and not read back: `from_dict`, `from_jsonl` and `read_records`
  recompute it. A file written by an earlier 1.x version and re-written keeps the
  `schema_version` it was read with although it now carries `guidance` (valid either way,
  since `guidance` is optional in the schemas).
- Problem codes of single index records (`file.*`, `walk.*`, `manifest.*`) have meanings in
  `PROBLEM_CODES` but no guidance entries of their own; the index caveats summarise them.

L23. **Capability registry** (`aiimagekit.capabilities`, D-067..D-069).
- It covers the operations listed in INTEGRATION.md. Array-level helpers and validators are
  listed in `NOT_CAPABILITIES` with a reason; colour-chart and marker configuration
  (`AnalysisConfig`) is hidden from the input schemas: `image.analyze` through the registry
  runs with the default configuration (use the Python API for regions, layouts, charts,
  white balance).
- `call()` checks arguments with a small JSON Schema subset (types, enums, required,
  unknown keys, array sizes, string length); it does not check that paths exist before
  calling, and does not confine paths to a folder: the host decides which paths an agent
  may name.
- The gate is a flag and an exception, not an approval workflow: `approve=True` is set by
  the host program. Nothing records who approved.
- `$step` results live in the caller's memory (`results`); there is no session store, so
  chaining across processes goes through files (`image.dataset.records.write` /
  `.read`, or the index and QA JSONL through the Python API).
- `image_pixels` arguments are loaded with the default `LoadLimits`.
- Availability checks only whether optional packages can be found (`find_spec`), not
  whether they import or have a compatible version.
