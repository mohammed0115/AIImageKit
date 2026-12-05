# Test Strategy

| Field | Value |
|---|---|
| Status | PROPOSED. MVP-A already follows most of §1–§3 (reported: 152 tests, synthetic oracles) |

## 1. Layers of testing

| Layer | What | Tools |
|---|---|---|
| Unit | every function, every error path, every limit at ±1 | pytest, `-W error` |
| Oracle | analytic truth (rendered scenes, known homographies, Sharma 2005 ΔE pairs) and second implementations (OpenCV vs NumPy, scikit-image, colour-science as dev-only oracles) | pytest |
| Property-based | invariants: rotation-invariance of LBP, determinism, idempotent normalisation, bounds of scores | Hypothesis (dev dependency) |
| Fuzz | `load_image` and public APIs with mutated headers and random arguments; only `AIImageKitError` may escape | Hypothesis + malformed-file corpus |
| Security | bombs, truncations, format confusion, multi-frame, GPS files, bidi controls, no network, no pickle | pytest + static AST scans |
| Architecture | layer imports, no cycles, forbidden imports (aidatasetkit, consumer code, network libraries, pickle) | AST test, run from day one |
| Contract | schema-shape version guard; `to_dict()` JSON-safety; error pickling; model-registry completeness | pytest parametrised over live registries |
| Integration | scenarios A–H (`SCENARIO_CATALOG.md`); AIDatasetKit cross-venv test is skipped when that package is absent | pytest markers |
| Real data | local evaluation (`aiimagekit.evaluate`) on photos kept outside git with human `*.expect.json` sidecars (exists on mvp-a) | local only |
| Optional extras | the suite passes with no extra installed; each extra has its own job | CI matrix |

## 2. Determinism and tolerances

Fixed seeds. Numeric tolerances instead of byte equality for decoded and resampled pixels
(±1 code value across library versions). Golden JSON compared with keys sorted and floats
rounded. Decoder versions are recorded in evidence.

## 3. Test data rules

Synthetic data only in git. No client images. Generated fixtures are produced by code in
`tests/` (mvp-a `tests/synth.py` pattern). Model files are never in git (AII-OD-11).

## 4. CI matrix (proposal)

Linux, Windows and macOS × Python 3.12, 3.13, 3.14 × {minimum pinned floors, latest}. Plus a
"no extras" job, an "extras" job and a scheduled advisory-scan job. Claims are made only from
CI runs on the exact SHA (AIDatasetKit G11 lesson).

## 5. Defects

Each defect gets a regression test that fails before the fix and passes after it
(AC-GEN-5). Findings from independent reviews are registered unfiltered (AIDatasetKit
D-052/D-061 practice).
