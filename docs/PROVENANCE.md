# Provenance

Requirements for MVP-A were informed by a private proof of concept owned by a third party.
**No code was copied.** Every module is a fresh implementation in this repository from
published methods (papers, standards, and the OpenCV / NumPy / Pillow APIs as documented by
those projects).

The proof of concept was used **only as a requirement source**: which capabilities a real
consumer needs, typical thresholds, failure modes and test ideas. It is not named here and no
part of it (code, data, file names or paths) is part of this repository. The table records,
per module, which requirement was informed and which published method the fresh implementation
follows, so the boundary can be audited.

## Requirements and method sources per module

| Requirement (informed by the private proof of concept) | AIImageKit module (fresh) | Method source |
|---|---|---|
| a reference-free blur number, clipped-highlight fraction, analysis on a downscaled copy | `quality/blur.py`, `quality/exposure.py`, `quality/report.py` | Crete et al. 2007 re-blur metric, here with a Gaussian re-blur rounded to the input grey levels and normalised to an ideal step (D-034), in 4 directions with structureless directions skipped and direction/anisotropy output; histogram statistics |
| verdict semantics: a missing measurement must never pass (`not_measured`), "worst of" aggregation | `core/types.py` `Verdict`, `worst`, `Measurement` | own contract design |
| CIEDE2000 colour difference, tested against published data | `color/delta_e.py` | Sharma, Wu, Dalal 2005 equations; tests use the full 34-pair published table |
| chart calibration, including a wrong white balance with uneven light | `color/chart.py` | linear least squares in *linear* RGB (IEC 61966-2-1 decoding), 3 models, leave-one-out, clipped-patch exclusion |
| white-reference checks (cast C*, L* range, quadrant uniformity); region colour + hex | `color/measure.py`, `color/convert.py` | CIE 15 (Lab), IEC 61966-2-1 (sRGB); linear-light averaging |
| colour without a physical chart (owner decision OD-B; not taken from the proof of concept) | `color/illuminant.py` | grey-world: Buchsbaum 1980; white-patch / max-RGB: Land and McCann 1971 (retinex), robust percentile variant; shades-of-grey: Finlayson and Trezzi 2004; first-order grey-edge: van de Weijer, Gevers and Gijsenij 2007; framework and survey: Gijsenij, Gevers and van de Weijer 2011 |
| accuracy reporting of illuminant estimates | `color/illuminant.py` `angular_error_*` | recovery angular error as used on the Gehler et al. 2008 / Shi and Funt re-processed and NUS (Cheng, Prasad and Brown 2014) benchmarks; reproduction error: Finlayson and Zakizadeh 2014; summary statistics: Hordley and Finlayson 2006 |
| white balance from a neutral reference or an estimate | `color/white_balance.py` | von Kries coefficient law (diagonal gains); Bradford chromatic adaptation, Lam 1985 (matrix as published); D65 and sRGB primaries IEC 61966-2-1; illuminant A white CIE 15:2004 (tests) |
| test strategy for chart-free colour | `tests/color_scenes.py` | own scenes: channel-rotated tiles so every per-channel statistic is equal, rendered under known diagonal and Bradford lights; transfer function and matrices typed independently in the test |
| marker-based plane pose and a marker-free quadrilateral fallback; sub-pixel corner accuracy | `geometry/markers.py`, `geometry/quad.py` | Garrido-Jurado et al. 2014 (ArUco, via OpenCV `ArucoDetector`), RANSAC (Fischler and Bolles 1981) + refit; Otsu 1979 in both polarities, total-least-squares side lines, half-pixel edge correction |
| homography helpers, pixels-per-unit at a point | `geometry/homography.py` | Hartley and Zisserman (planar homography, camera homography via Rodrigues), Jacobian-based `local_scale` |
| test strategy: synthetic scenes with known geometry and degradations | `tests/synth.py` | own scene: markers + 24-patch chart + known camera homography + linear-RGB distortion |
| an OpenCV build where ArUco detection is verified | `pyproject.toml` | DECISION_LOG D-003 / D-018 (re-gated by the geometry tests) |
| acceptance numbers: colour dE2000 mean <= 3 and max <= 6; residual glare <= 1 % of surface | defaults of `CalibrationThresholds`, `GlareThresholds.max_fraction` | documented, provisional defaults; to be re-calibrated on owned data |

Capabilities of the proof of concept that were **not** taken into AIImageKit
(application-specific): video tracking, mosaicking/stitching, a capture "stop" gate with
coverage cells, rig refinement, error budgets, and any web framework, session or product logic.

Algorithms shared with the proof of concept are public techniques (re-blur, CIEDE2000, ArUco,
homography fitting, sRGB/Lab). Where two implementations of one published formula look alike,
it is because both follow the same paper or standard; the code here was typed independently
and differs in structure, naming, coverage and tests.
