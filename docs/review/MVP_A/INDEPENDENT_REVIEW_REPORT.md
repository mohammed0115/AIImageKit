# Independent review — AIImageKit MVP-A

Reviewer model: Grok 4.7

Repository `/home/mohammed/AIImageKit-review`, branch `review/mvp-a-independent`. The tree under review is `dc627f8`. The package and `tests/` were not modified. There is no older product baseline; this is new code.

## Environment

`~/.venvs/aiimagekit/bin/python` is Python 3.12.14 with numpy 2.2.6, Pillow 13.0.0 and opencv 4.12.0. The project requires `opencv-python-headless>=4.12.0.88,<4.13`. `aiimagekit.__file__` resolved to this tree. Probes ran from `~` with `python -P` and `PYTHONPATH` set to the tree, one process at a time. Oracles were hand-built files, numpy, an independent IEC/CIE implementation, and OpenCV only where it supplied a blur, a warp or a marker bitmap. The repository's own tests were not used as oracles.

The first pass started on `18c665e`. The branch then moved to `dc627f8`. Results below are for `dc627f8` unless a sentence names the earlier commit.

## Result

Loading, exposure, glare, noise, colour difference, chart correction and marker pose match the independent oracles. A 64 MP PNG is refused by the library's own pixel limit before decode. PNG orientation tags 1–8 match a hand rotation. On `dc627f8` a TIFF with tag 6 is recorded as 6, `original_size` stays the stored size, and the pixels are upright. A 70-frame TIFF exceeds the default frame limit and raises `ImageTooLargeError` (`limit_name=max_frames`, `limit_value=64`); the exception pickles. With the limit raised, the count is 70. JPEG, TIFF and PNG files that carry an artist string, a description and a GPS block report those kinds and do not copy the strings or the coordinate digits into `to_dict()` or `analyze().to_json()`. Strict mypy 2.4.1 and ruff are clean on this tip. The schema file matches the schema object in code.

Three items were written into `REVIEWER_FINDINGS.csv`.

**RVI-001 (P2), still present on `dc627f8`.** On a 4 px checker the re-blur score rises from 0.1315 to 0.7019 at Gaussian sigma 0.4, then falls. From sigma 1.2 the default blur verdict is pass. At sigma 6 the score is 0.1061, below the sharp image, while Laplacian variance has collapsed from about 2.7e5 to about 6. Limitation L1 says a very long blur saturates near 0.5–0.6, which would still fail the default limit of 0.45. The measured curve does not stay there; heavier blur is accepted and mild blur is rejected.

**RVI-002 (P2), found on `18c665e`, does not reproduce on `dc627f8`.** On the earlier tip a TIFF orientation tag was consumed during decode and then reported as absent. The same constructed file now records tag 6 and keeps the stored size.

**RVI-003 (P3), found on `18c665e`, does not reproduce on `dc627f8`.** mypy 2.4.1 reported 11 strict errors on the earlier tip and reports none on this one.

Counts on `dc627f8`: VERIFIED 28, PARTIAL 2 (b1 blur monotonicity, f1 folder harness not executed), REFUTED 0. Detail is in `CLAIMS_VERIFIED.md`.

REVIEW_VERDICT: ACCEPT_WITH_FINDINGS
