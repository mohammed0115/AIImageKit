# Acceptance Criteria

| Field | Value |
|---|---|
| Status | PROPOSED. Capability-specific numbers are in `CAPABILITY_MATRIX.csv` (column `acceptance_criteria`). This file defines the **status ladder** and the **common gates** |

## 1. Status ladder (per capability)

| Status | Requires |
|---|---|
| proposed | a row in the matrix |
| in progress | an authorised wave and a branch |
| implemented | code, unit tests, a commit SHA, and the matrix updated |
| verified (synthetic) | an independent oracle on synthetic data (analytic truth or a second implementation). Evidence file committed |
| verified (real) | a gold-set run with recorded hardware, RSS and data datasheet. No client data in git |
| certified | verified (real or synthetic, as the row requires) **and** reviewed by a reviewer outside the implementer's model family (ChatGPT or a human), with CI green on the exact SHA and owner acceptance |

These match MVP-A's own levels (implemented / verified (synthetic) / verified (real)) and add
**certified** (AIDatasetKit lesson: no seal before independent review and remote CI).

## 2. Common gates (every wave)

| ID | Gate |
|---|---|
| AC-GEN-1 | All tests pass with `-W error`. ruff clean. `mypy --strict` reports 0 errors with no baseline file |
| AC-GEN-2 | CI green on the exact candidate SHA: Linux, Windows, macOS × supported Python versions × the minimum and latest dependency sets |
| AC-GEN-3 | Architecture/layering, offline/hygiene, and schema-shape version tests pass |
| AC-GEN-4 | Public-API fuzz: only `AIImageKitError` subclasses escape |
| AC-GEN-5 | Every defect fixed in the wave has a regression test that fails before the fix and passes after it |
| AC-GEN-6 | Matrix, CHANGELOG and limitations updated. Status documents are regenerated from the matrix, not hand-edited |
| AC-GEN-7 | No new dependency without a licence row in `08` and a decision |
| AC-GEN-8 | Benchmarks re-run serially for touched capabilities, and the JSON evidence is committed (`BENCHMARK_STRATEGY.md`) |

## 3. Security gates

| ID | Gate |
|---|---|
| AC-SEC-1 | Bomb, truncated and format-confusion corpus: 100 % refused with library errors and bounded RSS |
| AC-SEC-2 | No network: socket `connect` intercepted in tests. No pickle and no `trust_remote_code` (static scan) |
| AC-SEC-3 | Dependency floors meet known advisories (OpenCV ≥ 4.12.0 etc.). Advisory scan clean or exceptions recorded |
| AC-SEC-4 | Privacy: no metadata values, paths beyond base names, or pixel data in logs/errors |

## 4. Model gates (W4+)

| ID | Gate |
|---|---|
| AC-MODEL-1 | Model card complete: four licence fields, SHA-256, source URL, citation |
| AC-MODEL-2 | Licence review recorded: class allowed, or accepted by owner decision |
| AC-MODEL-3 | Tampered file and missing extra fail with the right errors. No download is attempted |
| AC-MODEL-4 | CPU reference outputs reproduced within the stated tolerance. GPU parity, if offered |
| AC-MODEL-5 | Accuracy measured on the owned gold set, with confidence intervals (`05` §5) |

## 5. MVP-A certification conditions (proposal)

1. Fix AII-DEF-001 (OpenCV floor) and re-run the ArUco tests.
2. Independent review of the `mvp-a` branch.
3. A first real-photo run on owner-provided images (AII-OD-15), with thresholds re-checked.
4. Registers merged (AII-D-010).
