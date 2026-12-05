# Defect Register

| Field | Value |
|---|---|
| Scope | Defects observed by the research branch during a **read-only** review of `mvp-a` at `18c665e` (2026-12-04). The fixes belong to the mvp-a stream. This branch changes no code |
| Severity | P1 = must fix before certification; P2 = fix in the next wave; P3 = minor |

| ID | Sev | Component | Observation | Evidence | Proposed fix | Owner | Status |
|---|---|---|---|---|---|---|---|
| AII-DEF-001 | P1 | packaging / security | `opencv-python-headless==4.10.0.84` is pinned (MVP-A D-003). CVE-2025-53644 (NVD: 4.10.0 and 4.11.0 affected; fixed in 4.12.0; NVD CVSS 3.x 9.8, other scorers lower). The loader decodes with Pillow, not OpenCV (`git grep imdecode/imread` found none), so exposure is reduced but not zero for consumers that call OpenCV decoders. Scanners will flag the pin, and it blocks updates | NVD CVE-2025-53644; mvp-a `pyproject.toml` | Move to the newest 4.x ≥ 4.12 (or 5.x) that passes the ArUco tests. Record the version in the ArUco test evidence | mvp-a stream | OPEN |
| AII-DEF-002 | P2 | io | No frame-count limit. `n_frames` is read for every multi-frame file; for TIFF this can walk every IFD | mvp-a `io/loader.py` (`n_frames = getattr(img, "n_frames", 1)`) | `max_frames` limit; avoid a full IFD walk (IO-09) | W1 | OPEN |
| AII-DEF-003 | P2 | io / privacy | GPS and other EXIF presence is not reported in `LoadedImage.to_dict()`. Outputs carry no metadata values (good), but callers cannot tell that a file has GPS | mvp-a `LoadedImage` fields | IO-07 | W1 | OPEN |
| AII-DEF-004 | P3 | core / types | `LoadedImage.rgb` is annotated as `BGRImage` (the alias name means BGR). The data is correct, the type name misleads | mvp-a `io/loader.py` | add an `RGBImage` alias or a neutral `ImageU8` | W1 | OPEN |
| AII-DEF-005 | P2 | governance | Two registers would be parallel sources of truth: mvp-a `docs/DECISION_LOG.md` uses D-001…D-017, while `docs/cto/DECISION_LOG.md` uses AII-D-*. Same for the capability matrix | both branches | AII-D-010 | integration owner | OPEN |
| AII-DEF-006 | P3 | io tests | EXIF orientation tags 2, 4, 5 and 7 (mirrored) are not separately tested (mvp-a matrix a5 says so) | mvp-a `docs/CAPABILITY_MATRIX.md` | add the four cases | W1 | OPEN |

No defect was found that shows third-party code being copied. The provenance spot check is
described in `CONSUMER_INTEGRATION.md` §4, and the full clean-room review is risk AII-R-03.
