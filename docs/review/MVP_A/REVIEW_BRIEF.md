# Independent Review of AIImageKit MVP-A

**Reviewer:** a model family different from the one that wrote MVP-A (state the exact model). The implementer's own tests are not independent.

## Under review
- Repo `/home/mohammed/AIImageKit-review`, branch `review/mvp-a-independent` (= `mvp-a` @ dc627f8, after W1 hardening). There is no baseline: this is new code.
- Read: `README.md`, `docs/MVP_A_REPORT.md`, `docs/CAPABILITY_MATRIX.md`, `docs/limitations.md`, `docs/DECISION_LOG.md`, `docs/PROVENANCE.md`, `docs/INTEGRATION.md`, `docs/visual_context.schema.json`, then `aiimagekit/` and `tests/`.
- Environment: `PY=~/.venvs/aiimagekit/bin/python` (py3.12, numpy, opencv-python-headless 4.12.0.88). `PYTHONPATH=$PWD $PY -m pytest -q -p no:cacheprovider tests/<file>.py`.

## Verify with your OWN oracles (not the agent's tests)
1. **Safe loading:** decompression bombs (huge declared dimensions in a tiny PNG/JPEG/TIFF/GIF/WebP), truncated/corrupt files, wrong extension vs magic bytes, EXIF orientation 1–8 (pixel-exact vs a hand-rotated array), ICC conversion, animated/multi-frame files, 16-bit and alpha images, grayscale/CMYK/palette, path handling. Every failure must be a library exception, never a crash or a silent wrong image.
2. **Quality:** blur score monotonic in Gaussian sigma; motion-blur direction; exposure fractions vs counted pixels; glare vs drawn highlights; noise sigma recovery — on images you generate yourself, plus edge cases (flat image, all-black, all-white, 1×1, huge aspect ratio).
3. **Geometry:** ArUco detection and homography vs a known synthetic warp (corner error in px); rectification output size and pixels-per-mm; degenerate inputs (collinear markers, one marker, mirrored).
4. **Colour:** sRGB↔Lab vs the CIE formulas (or `colour-science` if you install it in a throwaway venv under `~/.cache`); CIEDE2000 vs the Sharma 2005 table; chart correction improving ΔE on held-out patches; refusal when the chart is missing/partial.
5. **Visual context:** schema validity, versioning, no pixel data or file paths leaking into the context, deterministic output, honest distinction between measured/estimated/unknown.
6. **Engineering:** mypy strict 0, ruff, no network imports, layering (tests/test_layering.py), error codes and limit fields (CORE-01), frame limit (AII-DEF-002), metadata presence-only reporting with no values leaking (AII-DEF-003), EXIF orientation incl. TIFF (AII-DEF-006). Licence Apache-2.0. Provenance: docs/PROVENANCE.md claims a fresh implementation from published methods; check each module's method source is real and correctly applied.

## Do not
Modify `aiimagekit/` or `tests/`; write only under `docs/review/MVP_A/`; commit only to `review/mvp-a-independent`; no push/merge/tag/publish; synthetic images only (no downloads); one probe at a time, memory-capped (RAM is limited).

## Deliverables (`docs/review/MVP_A/`)
`CLAIMS_VERIFIED.md` (each capability: VERIFIED / PARTIAL / REFUTED with evidence), `REVIEWER_FINDINGS.csv` (id RVI-001…, severity P0–P3, location, summary, repro, expected, observed), `repro/` one script per finding, `INDEPENDENT_REVIEW_REPORT.md` ending with `REVIEW_VERDICT: ACCEPT | ACCEPT_WITH_FINDINGS | REJECT`.

## Wording rule
Do not write any company or application name of a library consumer in any file. Refer to consumers generically.
