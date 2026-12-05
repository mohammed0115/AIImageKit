# Capability matrix (MVP-A, 0.1.0a1, with W1 hardening and W2 chart-free colour)

> Single source for capability status of the code on this branch; the program-level capability
> CSV lives on the research branch `research/cto-aii-001` (`docs/cto/CAPABILITY_MATRIX.csv`).
> See the scope note in `docs/DECISION_LOG.md` (AII-DEF-005).

Status values: **implemented** = code + unit tests; **verified (synthetic)** = checked against an
independent oracle on generated images; **verified (real)** = checked on real photos with human
expectations. Nothing is *verified (real)* yet: no real photos have been evaluated.

| # | Capability | API | Status | Tests (file: count) | Oracle | Limits / notes |
|---|---|---|---|---|---|---|
| a1 | Format allow-list (JPEG, PNG, WEBP, TIFF, BMP), refusal names the format | `load_image`, `LoadLimits.allowed_formats` | verified (synthetic) | test_loader: 30 (a1-a4, a6, a7) | hand-built files of known format; GIF/PDF/HEIF magic bytes | HEIC/AVIF refused (no decoder dependency) |
| a2 | Byte, width, height, pixel-count limits | `LoadLimits` | verified (synthetic) | test_loader | files of known size; limits at +/- 1 | checked before decoding (header) |
| a3 | Decompression-bomb guard | `LoadLimits.max_pixels` | verified (synthetic) | test_loader | 60-byte PNG declaring 100 000 x 100 000 | |
| a4 | Corrupt / truncated input -> `ImageLoadError` | `load_image` | verified (synthetic) | test_loader | half a JPEG, bad PNG, empty input | |
| a5 | EXIF orientation (1-8) applied and recorded; switch-off honoured on every format | `LoadedImage.exif_orientation` | verified (synthetic) | test_orientation: 28 | numpy fliplr/flipud/rot90/transpose oracles, pixel-exact: all 8 tags on PNG; 2/4/5/7 on JPEG, TIFF, lossless WebP; switch-off on plain and LZW TIFF | fixed TIFF (D-019) |
| a6 | ICC profile -> sRGB, recorded; bad profile -> warning | `LoadedImage.converted_to_srgb` | verified (synthetic) | test_loader | hand-built linear-gamma ICC: expected 255*srgb(v/255) +/- 2 | CMYK/gray conversions untested |
| a7 | 16-bit reduce, alpha drop, multi-frame first frame | `load_image` | verified (synthetic) | test_loader | exact values (v*257 -> v) | alpha is dropped, not composited |
| a8 | Frame-count limit, bounded counting, first frame analysed | `LoadLimits.max_frames`, `LoadedImage.n_frames`, `.frame_index` | verified (synthetic) | test_frames: 10 | hand-built TIFF IFD chains (incl. circular, 10 000 pages); APNG / animated WebP | default 64 (D-020) |
| a9 | Metadata presence (kinds only), GPS flag, privacy finding | `LoadedImage.metadata_present`, `.gps_present`, `input.identifying_metadata` | verified (synthetic) | test_metadata: 13 | hand-built JPEG APP1 EXIF+GPS IFD, APP1 XMP, APP13 IPTC, COM; Pillow-written EXIF/TIFF/PNG tags; output scanned for the written values | presence only; no stripping on save yet (IO-08) |
| a10 | Error contract: codes, uniform limit fields, pickle | `ERROR_CODES`, `ResourceLimitError` | verified (synthetic) | test_errors: 11 | limits at +/- 1 on known files; pickle round-trip | D-022 |
| b1 | Blur: re-blur score (0 sharp - 1 blurred; Gaussian re-blur sigma 0.7, D-034), verdict, flat image not_measured, Laplacian variance | `assess_blur`, `reblur_score` | verified (synthetic) | test_quality: 35 (b1-b4); test_blur_monotonic: 30 | ideal step exactly 0, 1-px stripes 0, ramp ~1; pure sinusoid = analytic `(H - w0)/(1 - w0)`; verdict monotone over Gaussian sigma 0-8 on nine textures at two contrasts, sigma >= 1.5 fails; review repro (RVI-001) as regression; Laplacian variance as collapse oracle | content-dependent: smooth surfaces read as blurred, near-pure patterns of period <= 6 px pass, sensor noise reads as detail (limitations L1) |
| b1m | Blur direction + anisotropy (motion vs defocus), from a sigma 2.5 re-blur (D-034) | `BlurReport.worst_direction_deg`, `.anisotropy` | verified (synthetic) | test_quality | motion kernels at known angles; Gaussian defocus isotropic | 4 directions only (0/45/90/135 deg) |
| b2 | Exposure: mean luma, crushed shadows, clipped highlights, status under/over/both | `assess_exposure` | verified (synthetic) | test_quality | exact pixel fractions; known gain | thresholds provisional |
| b3 | Glare (specular highlights): area fraction, regions, verdict | `assess_glare` | verified (synthetic) | test_quality | painted discs: exact pixel area and count | white objects in the scene count as glare (L3) |
| b4 | Noise sigma (Immerkaer), verdict | `assess_noise` | verified (synthetic) | test_quality | added Gaussian noise sigma 1-10 recovered within 8 % | texture inflates the estimate (L4) |
| c1 | Homography fit (LS / RANSAC + refit), reprojection, px-per-unit | `fit_homography`, `local_scale` | verified (synthetic) | test_geometry: 17 (c1-c4) | analytic f/Z; known homographies; injected outliers | |
| c2 | ArUco detection + plane pose from a marker layout | `detect_markers`, `estimate_plane_pose` | verified (synthetic) | test_geometry | scenes rendered through a known camera homography: max error <= 0.2 px, 6 markers | 2 markers on one side: 2.1 px extrapolation error |
| c3 | Dominant quadrilateral detection (no markers) | `detect_quad` | verified (synthetic) | test_geometry | anti-aliased quads with known corners: < 0.6 px | needs contrast object/background; not a general document detector |
| c4 | Rectification (plane region or quad) | `rectify_plane`, `rectify_quad` | verified (synthetic) | test_geometry | rectified view vs original plane canvas (median abs diff <= 1) | no lens-distortion model |
| d1 | sRGB <-> Lab (D65), hex | `bgr_u8_to_lab`, `lab_to_hex` | verified (synthetic) | test_color_basics: 45 (d1-d2) | published primaries (+/- 0.05); OpenCV as independent implementation (< 0.4 dE) | assumes sRGB input (after ICC conversion) |
| d2 | CIEDE2000, CIE76 | `delta_e_2000` | verified | test_color_basics | Sharma et al. 2005, all 34 pairs, both orders, 5e-5 | |
| d3 | (optional) Chart sampling, correction (diagonal / 3x3 / affine), dE before/after, leave-one-out, verdict | `sample_chart`, `calibrate`, `calibrate_from_image` | verified (synthetic) | test_color_chart: 13 (d3-d5) | 24-patch chart with known Lab, known linear-RGB distortion: after-dE mean 0.19-0.36 | reference chart values must come from the chart vendor (L7) |
| d4 | Region colour (linear-light mean Lab, hex, spread, clipping), optional chart correction | `measure_region` | verified (synthetic) | test_color_chart | uniform patch; half black/white -> L* of 0.5 linear | |
| d5 | White-reference check (cast C*, L*, uniformity) | `check_white_reference` | verified (synthetic) | test_color_chart | known cast: chroma equals analytic Lab; ramp -> uniformity fail | judges the capture, not the surface colour |
| d6 | Illuminant estimation without a chart: grey-world, white-patch (robust percentile), shades-of-grey, grey-edge; assumption checks, refusal | `estimate_illuminant`, `estimate_all`, `method_spread_deg` | verified (synthetic) | test_color_illuminant: 43 (d6, d8) | channel-symmetric scenes rendered under known lights (diagonal; Bradford D65 -> A by hand): 8-bit max error grey-world 0.08, white-patch 0.27, shades-of-grey 0.04, grey-edge 0.06 deg; 16-bit <= 0.001; single-colour/black/clipped scenes flagged or refused | relative only (L15); checks necessary not sufficient (L16) |
| d7 | White balance from a neutral reference surface or an estimate; von Kries / Bradford to D65; cast before/after | `white_balance`, `correction_matrix`, `apply_correction` | verified (synthetic) | test_color_white_balance: 25 | same reflectances under a neutral light of equal Y: mean dE2000 < 0.6 (8-bit), reference C* after < 0.5 (8-bit) / < 0.05 (16-bit); Bradford vs hand-computed D65 -> A inverse; idempotence; inverse round trip <= 2 codes | reference neutrality cannot be checked (L15) |
| d8 | Angular error metrics (recovery, reproduction) and benchmark summary statistics | `angular_error_deg`, `reproduction_angular_error_deg`, `angular_error_stats` | verified | test_color_illuminant | hand-computed values (90 / 45 deg, 1..8 quartiles) | |
| e3 | Chart-free white balance in the VisualContext (optional section, relative accuracy label, method disagreement) | `AnalysisConfig.white_balance`, `WhiteBalanceSettings` | verified (synthetic) | test_analyze_white_balance: 8 | end-to-end scenes with known light | schema 1.2.0 |
| e1 | VisualContext (versioned JSON, findings with stable codes, summary) | `analyze`, `VisualContext.to_dict/to_json/summary` | verified (synthetic) | test_analyze: 10 | end-to-end scenes with known truth; deterministic JSON | schema 1.2.0 |
| e2 | JSON Schema + validator, schema file in sync | `JSON_SCHEMA`, `validate_context`, `docs/visual_context.schema.json` | implemented | test_analyze | file == code | validator is structural, not full JSON Schema |
| f1 | Photo-folder evaluation harness | `aiimagekit.evaluate`, `tools/evaluate_folder.py` | implemented | test_evaluate: 2| human `*.expect.json` sidecars | no real photos evaluated yet |
| g1 | Hygiene: no network, no framework, no client vocabulary | - | verified | test_package_hygiene: 4 | AST scan of imports; SHA-256 digests of banned word tokens over the package and the repository text (OD-D) | |
| g2 | Subpackage layering | - | verified | test_layering: 3 | AST scan of relative and absolute imports; checker tested on synthetic violations | D-024 |
| - | Texture analysis | - | not started | - | - | out of MVP-A time |

Totals: 327 tests pass, 0 skipped. ruff: clean. mypy --strict on the
package: 0 errors, no ignores in the package.
