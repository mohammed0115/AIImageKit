# Release Strategy

| Field | Value |
|---|---|
| Status | PROPOSED. Releases, tags, merges to `main` and PyPI are **owner decisions** (AGENTS.md §2, §4) |

## 1. Versioning

- The package uses SemVer. mvp-a is at `0.1.0a1`. Pre-1.0 minors may break the API, and every
  break gets a CHANGELOG entry.
- Schemas (VisualContext, OCRResult, records) are versioned independently of the package.
- Model cards are versioned independently, and every result records the card version.

## 2. Channels

| Stage | Distribution | Who decides |
|---|---|---|
| Alpha (0.x a) | git SHA pin by consumers (AII-OD-05) | owner |
| Beta (0.x b) | private index or GitHub release artefacts | owner |
| 1.0 | PyPI `aiimagekit` (name free on 2026-12-04; AII-OD-12) after the licence decision AII-OD-01 | owner |

## 3. Supported environments (proposal AII-D-012)

CPython 3.12–3.14 on Linux x86_64/aarch64, Windows x86_64 and macOS arm64, claimed only where
CI is green on the release SHA. 3.11 support ends at the first beta. 3.15 is added when
onnxruntime, colour-science (if it is an extra) and the core wheels exist.

## 4. Release checklist

1. All gates in `ACCEPTANCE_CRITERIA.md` pass for the capabilities included.
2. Licence re-check of every dependency and model card against `08`. SBOM generated.
3. Advisory scan clean, or exceptions recorded in the decision log.
4. Benchmark JSON for the release SHA.
5. CHANGELOG, limitations and matrix status regenerated from data.
6. Independent review completed (AII-D-001).
7. Owner GO recorded. Tag created by the owner.

## 5. Merge policy

`main` receives only reviewed, CI-green fast-forward merges approved by the owner. Research
and wave branches stay unmerged until then. This branch (`research/cto-aii-001`) is pushed
for review only.
