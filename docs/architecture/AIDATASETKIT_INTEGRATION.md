# AIDatasetKit Integration

| Field | Value |
|---|---|
| Status | **PROPOSED — NOT IMPLEMENTED** |
| Constraint | No circular dependency. Each library can be installed, imported and tested without the other |
| AIDatasetKit facts (read-only, worktree `AIDatasetKit-r1` @ `8e7e866`) | `requires-python >=3.11`; core deps numpy, pandas, scipy, scikit-learn; ingests tabular formats (delimited, JSON text, Excel, columnar/Parquet/Feather, Arrow IPC, SQLite, XML/YAML tables); its `docs/limitations.md` lists images as out of scope |

## 1. Division of responsibility

| Concern | AIImageKit | AIDatasetKit |
|---|---|---|
| Pixels, decoders, image metadata, visual measurements | yes | no |
| Per-image records (one row per image: size, format, quality numbers, verdicts, hashes) | produces | consumes as an ordinary table |
| Dataset statistics, distributions, drift, segment comparison, audit verdicts over the records | no (only image-specific checks like near-duplicates) | yes |
| Labels/annotation tables (class balance, label errors) | supplies image-side evidence | analyses the table |

## 2. Integration pattern: data contract, not imports

```
AIImageKit                                   AIDatasetKit
audit_image_folder(dir) ──► ImageRecordSet ──► export(path, "jsonl" | "csv" | "parquet")
                                                        │  (file on disk, schema-versioned)
                                                        ▼
                                             load_table(path) ─► profile / audit / context
```

- AIImageKit writes an **image-record table** with a published schema
  (`aiimagekit.records`, version 1.0): `image_id` (sha256 of bytes), `relpath` (relative,
  never absolute), `format`, `width`, `height`, `megapixels`, `bytes`, `exif_orientation`,
  `gps_present`, `blur_score`, `blur_verdict`, `exposure_status`, `glare_fraction`,
  `noise_sigma`, `quality_verdict`, `phash` (hex), `duplicate_group`, `load_error_code`,
  plus `schema_version`, `library_version` as file-level metadata (sidecar
  `*.schema.json`).
- CSV and JSON Lines need no extra dependency on either side. Parquet only if
  `pyarrow` is present (optional on both sides).
- AIDatasetKit treats the file as any other table; no AIImageKit import is needed.

## 3. Optional thin bridge (later, only if needed)

If a programmatic hand-off is wanted, a **third distribution** `aiimagekit-aidatasetkit-bridge`
(or a module in AIDatasetKit's own optional extra) may depend on both; neither core package
depends on it. Inside AIImageKit, `aiimagekit.interop` only produces plain Python
records / file writes and never imports `aidatasetkit` (enforced by the hygiene test).

## 4. Shared conventions worth aligning (not shared code)

| Convention | AIDatasetKit | Proposal for AIImageKit |
|---|---|---|
| Context for AI agents | analytical context v1 (JSON Schema 2020-12, sections with status and truth kind, provenance, 256 KiB budget) | VisualContext evolves to the same section/status/truth-kind vocabulary (`CORE_IMAGE_CONTRACT.md` §7) so an agent can read both |
| Verdict ladder | ready / ready_with_warnings / review_required / blocked | Map image `Verdict` + findings to the same four labels in the records export (`dataset_readiness`) |
| Error codes and limit fields | normalised in R3-B | same field names (`limit_name`, `limit_value`, `observed_value`) |
| Python support | ≥3.11 | ≥3.11 for MVP-A; see `docs/cto/RELEASE_STRATEGY.md` §3 (NumPy latest needs ≥3.12) |

## 5. Scenario H acceptance (see `docs/cto/SCENARIO_CATALOG.md`)

Given a folder of synthetic images, AIImageKit exports a records file; AIDatasetKit (installed
in a separate venv, unmodified) loads it and profiles it without errors; the two venvs never
contain each other's package. Test lives in AIImageKit as an optional, skipped-when-absent
integration test.

## 6. Sequencing note

AIDatasetKit decision D-060 (2026-12-04) said AIImageKit starts after AIDatasetKit is
finished; owner decision AII-D-002 (hybrid path, same day) started MVP-A in parallel. This
integration therefore waits until AIDatasetKit's record loading is stable; no change is
requested in AIDatasetKit.
