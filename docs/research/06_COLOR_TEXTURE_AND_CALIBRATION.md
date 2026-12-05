# 06 — Colour, Texture and Calibration

| Field | Value |
|---|---|
| Date | 2026-12-04 |
| Scenarios | A (flat material samples), B (product/scene analysis), C (measurement/calibration) |
| Status | Colour and geometry calibration exist on `mvp-a` (read-only review at `18c665e`). Texture is **not started** there (MVP-A report §1). All other items are proposals |
| Citations | `[S-KEY]` keys refer to `01_SCIENTIFIC_FOUNDATIONS.md` §9 |

## 1. Colour: scientific facts

| Fact | Consequence | Source |
|---|---|---|
| sRGB is defined with a piecewise transfer function and D65 white. Light adds linearly only in *linear* RGB | Averaging and white-balance gains must be computed on linearised values (MVP-A D-010/D-011 do this) | IEC 61966-2-1:1999 [S-SRGB] |
| CIE L\*a\*b\* is approximately perceptually uniform. ΔE00 (CIEDE2000) corrects known non-uniformities of ΔE76 | Colour differences are reported as ΔE00. Implementations must reproduce the published test pairs | CIE 15 colorimetry [S-CIE15]; Sharma, Wu & Dalal (published online 2004, vol. 30, 2005) [S-CIEDE2000] |
| A camera's RGB is not colorimetric. Its response depends on sensor sensitivities, illuminant and processing pipeline | A photo gives colorimetric values only after calibration against a reference chart under the same light | camera processing pipeline [S-RAMANATH] |
| A linear 3×3 correction is exact only if the sensor satisfies the Luther condition. Root-polynomial regression improves accuracy and is exposure-invariant | MVP-A offers diagonal/3×3/affine models. Root-polynomial is a candidate next model, to be judged by leave-one-out ΔE | Finlayson, Mackiewicz & Hurlbert 2015 [S-FINLAYSON15] |
| Illuminant estimation without a chart (grey-world, white-patch, grey-edge, learned methods) is an ill-posed problem, and its accuracy depends on the scene | Chart-free colour must be labelled "estimated" and never reported as a measured value | Buchsbaum 1980 [S-BUCHSBAUM]; Gijsenij et al. 2011 survey [S-GIJSENIJ] |
| Colourfulness can be estimated from opponent-channel statistics | Useful as a descriptive feature, not as a quality verdict | Hasler & Süsstrunk 2003 [S-HASLER] |
| Specular highlights carry the illuminant's colour (dichromatic reflection model) | Glare detection takes bright, low-saturation pixels (MVP-A D-009). White objects create false positives (MVP-A limitation L3) | dichromatic model, Shafer 1985 [UNVERIFIED citation: not re-checked today; MVP-A cites the model by name only] |
| Lab values of a physical chart need vendor reference data or a spectrophotometer reading | No chart values from memory (MVP-A report Q3). Reference data is owner-supplied (AII-OD-14) | — |

## 2. Colour: proposed capabilities beyond MVP-A

| ID | Capability | Method | Acceptance (proposal) |
|---|---|---|---|
| CO-07 | Root-polynomial correction model | [S-FINLAYSON15], degree 2 | leave-one-out ΔE00 not worse than 3×3 on GS-C. Report all models |
| CO-08 | Illuminant estimation (no chart) | grey-world / white-patch / shades-of-grey / grey-edge, output angular error when a chart is present | angular error reported vs the chart-derived illuminant; result labelled "estimated" |
| CO-09 | Dominant colours | k-means in Lab on linear-light means, with a pixel cap and a seeded RNG | deterministic for a given seed; ΔE00 between cluster and patch truth on synthetic images ≤ 1 |
| CO-10 | Spatial illumination non-uniformity map | low-pass of white-reference or grey-card regions | exists partly as MVP-A uniformity check; extend to a map |

colour-science is proposed as the **test oracle** (dev dependency) and as an optional extra.
Core colour maths stays NumPy-only (MVP-A).

## 3. Texture: scientific facts

| Family | What it captures | Source |
|---|---|---|
| Grey-level co-occurrence (GLCM / Haralick features) | second-order statistics: contrast, homogeneity, energy, correlation at given offsets | Haralick, Shanmugam & Dinstein 1973 [S-HARALICK] |
| Local Binary Patterns (rotation-invariant, uniform) | micro-structure. Grey-scale invariant | Ojala, Pietikäinen & Mäenpää 2002 [S-LBP] |
| Gabor filter banks | energy at scales and orientations. Grain direction | Manjunath & Ma 1996 [S-GABOR] |
| Fourier/autocorrelation periodicity | repetition period of tiled patterns | standard signal processing (no single source claimed) |
| Learned descriptors | material recognition in uncontrolled photos | DTD [S-DTD] for describable attributes; MINC [S-MINC] for material categories |

**Scientific caution.** Classical descriptors work under controlled capture (scale, lighting
and resolution known). Material *category* recognition "in the wild" relies on learned models
trained on datasets whose terms restrict commercial use (`05` §3). The prior study reached the
same conclusion (branch `cto-aii-001-foundation-docs`, finding 8).

## 4. Texture: proposed capabilities (MVP-A scope item "texture", not started)

The MVP-A report asks which texture question comes first (Q7). Proposal: start with
measurable, physically interpretable descriptors on **rectified, scale-known** images
(after GE-04/GE-05):

| ID | Capability | Output | Oracle |
|---|---|---|---|
| TX-01 | Texture strength (RMS contrast, GLCM contrast/homogeneity at physical offsets in mm) | numbers + offsets used | synthetic gratings and noise with analytic statistics; scikit-image `graycoprops` as second implementation |
| TX-02 | Dominant orientation and anisotropy (grain direction) | angle (deg), coherence 0–1 | rotated synthetic gratings (known angle) |
| TX-03 | Repetition period (tile size) | period in px and mm, confidence | synthetic tilings with known period |
| TX-04 | LBP histogram descriptor (for similarity between samples) | normalised histogram + version | scikit-image `local_binary_pattern` oracle |
| TX-05 | Texture similarity between two samples | χ² / histogram intersection distance + verdict vs threshold | synthetic pairs, then GS samples |

## 5. Geometric calibration and measurement

| Fact | Consequence | Source |
|---|---|---|
| A planar target maps to the image by a homography. Metric rectification needs the target's real size | Measurements on the plane are valid only for points on that plane | Hartley & Zisserman 2004 [S-HZ] |
| Lens distortion is not modelled by a homography | Sub-millimetre claims need a calibrated camera model; MVP-A states "no lens-distortion model" | Zhang 2000 [S-ZHANG00] |
| ArUco square fiducials give identity plus four corners. Corner refinement improves accuracy | MVP-A uses OpenCV's `ArucoDetector` with sub-pixel refinement | Garrido-Jurado et al. 2014 [S-ARUCO] |
| RANSAC fits robustly under outliers. A least-squares refit on the inliers improves accuracy | MVP-A D-012 re-classifies inliers after the refit | Fischler & Bolles 1981 [S-RANSAC] |
| Measurement uncertainty should be propagated and reported with a coverage factor | `PhysicalMeasurement` carries the uncertainty and its assumptions (`CORE_IMAGE_CONTRACT.md` §5) | JCGM 100:2008 (GUM) [S-GUM] |
| Spatial resolution (MTF) can be measured from a slanted edge | Candidate check "resolution adequate for the requested measurement" | ISO 12233 [S-ISO12233] (edition [UNVERIFIED]) |

Proposed geometry capabilities beyond MVP-A: GE-06 lens-distortion calibration from
multiple board views [S-ZHANG00]; GE-07 radial undistortion; GE-08 uncertainty propagation
for lengths and areas; GE-09 checks for out-of-plane height (refuse measurement when it is
violated); GE-10 deskew for documents.

## 6. Open questions

AII-OD-14 is decided (OD-B, 2026-12-05): there is no physical colour chart. Chart correction
stays optional and the default path must not need a chart. The next wave plans chart-free
calibration instead: a white/grey reference surface in the scene (MVP-A
`check_white_reference` as the starting point), illuminant estimation (CO-08) and white
balance, each reported with its uncertainty and never presented as colorimetric accuracy.
Not implemented yet. MVP-A Q7 (first texture question) stays open; the proposed answer is
TX-01 + TX-02 first.
