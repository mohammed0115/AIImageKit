# Review 2 — blur fix and chart-free colour

Reviewer model: Grok 4.7
Date: 2026-12-05
Code: detached `2b23470`
Package file: `/home/mohammed/.cache/aii-rev2/aiimagekit/__init__.py`
Stack: Python 3.12, numpy 2.2.6, opencv 4.12.0, Pillow 13.0.0

## RVI-001

The original failure does not reproduce. On the 4 px diagonal stripes, Gaussian blur no longer drives the score back under the default limit. The score is 0.013 when sharp, fails from sigma 0.75, and stays near 1.0 once the image is heavily blurred. Laplacian variance falls the whole way. The same is true of an 8 px checker, blocks, noise, a 1/f field, a 30 % contrast checker, and the noise image stored as uint16.

The documented exception is real. A 3 px checkerboard fails at sigma 0.75 with score 0.512, passes at sigma 1, 1.25, 1.5 and 1.75 (0.464, 0.461, 0.461, 0.378), and fails again from sigma 2. Limitations L1 says 0.51, then 0.38–0.46, then a fail from sigma 2. A period-6 sinusoid also crosses 0.5 more than once. L1 already says a pure period of 6 px cannot score above 0.5, so that crossing is the stated limit, not a new one.

No new reversal on the other textures.

## Chart-free colour

Grey-world on a scene whose reflectances average to grey recovers a known diagonal light to about 0.003 deg, against a hand angular error. Shades-of-grey stays under 0.1 deg. White-patch on a scene that actually contains a white patch is 0.17 deg. A single-colour image is flagged and not corrected unless `force=True`. Clipping is flagged. A green-dominated scene with one white patch leaves grey-world 25 deg off while that method's own check passes; `analyze` then reports a 44 deg method spread and a disagreement warning, which is what L16 describes.

A marked reference is neutralised to chroma 0 by both von Kries and Bradford. The two maps differ by 44 code values on a warm page. Both matrices match a hand implementation with gap 0. A scene adapted from D65 to illuminant A with a hand Bradford transform is recovered by grey-world to 0.001 deg.

Default analysis says `uncorrected`. Analysis with white balance applied to regions says `relative`. The stored note says the result is not colorimetric. Schema 1.2.0 accepts a document that omits `accuracy`. A 4-channel array is refused rather than composited. No chart was rendered, so the `chart` accuracy value was not observed.

No new findings.

REVIEW_VERDICT: ACCEPT
