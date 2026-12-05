# 01 — Scientific Foundations

| Field | Value |
|---|---|
| Directive | CTO-AII-001: scientific research before implementation |
| Date | 2026-12-04 |
| Status | RESEARCH. Facts are cited. Proposals are labelled **Proposal** |
| Bibliography | §9 is the **single bibliography** for docs 01–08 and the architecture documents. Each entry was checked on 2026-12-04 against Crossref (`evidence/citations_crossref_2026-12-04.json`), DOI/arXiv look-ups (`evidence/citations_ids_2026-12-04.json`) or the publisher's page, as stated per row. Entries that could not be confirmed are marked **NOT CONFIRMED**, and no claim depends on them alone |
| Prior work | The earlier study on branch `origin/cto-aii-001-foundation-docs` (2026-12-02; about 40 000 words, plus arXiv-ID checks) is a deeper secondary reference. This file does not copy it. Where we agree, the conclusions are restated with fresh verification |

## 1. The image as a measurement

A digital image is a sampled, quantised and processed record of scene radiance. Three facts
shape everything this library does:

1. **The pipeline is non-linear.** Demosaicing, white balance, colour matrices, tone curves,
   sharpening and compression transform sensor values before we see them [S-RAMANATH]. Pixel
   values are therefore not physical measurements until they are calibrated (§4).
2. **Sampling limits detail.** Detail beyond the system's MTF is lost. Blur and
   noise trade off against each other. Small marks, such as Arabic dots and fine texture, are
   the first casualties [S-ISO12233].
3. **Geometry is projective.** A pinhole camera maps a plane to the image by a homography.
   Metric measurement needs known references and a lens model [S-HZ], [S-ZHANG00].

**Proposal.** AIImageKit treats every output as a *measurement with assumptions*. It reports
the value, the method, the limit it was judged against, and what was not modelled. This is the
MVP-A `Measurement` / `Verdict` design, generalised in `CORE_IMAGE_CONTRACT.md`.

## 2. Image quality without a reference

| Method family | Idea | Strengths / limits | Source |
|---|---|---|---|
| Focus measures (Laplacian variance etc.) | high-frequency energy | fast, but depends on content; compare like with like | Pech-Pacheco et al. 2000 [S-PECH]; Pertuz et al. 2013 review of focus operators [S-PERTUZ] |
| Re-blur perceptual metric | compare an image with a blurred copy of itself. Sharp images change more | bounded 0–1 and less content-sensitive. MVP-A uses it in 4 directions | Crété-Roffet et al. 2007 [S-CRETE] |
| Noise σ estimation | Laplacian-difference mask averaged over the image | fast; texture inflates the estimate (MVP-A L4) | Immerkær 1996 [S-IMMERKAER] |
| Natural-scene-statistics NR-IQA | deviations from statistical regularities | BRISQUE needs training on MOS data. NIQE is "opinion-unaware" | Mittal et al. 2012 [S-BRISQUE]; 2013 [S-NIQE] |
| Learned NR-IQA | CNN/transformer regression to MOS | best correlation on benchmarks, but data and licences are restrictive | NIMA [S-NIMA]; MUSIQ [S-MUSIQ]; KonIQ-10k [S-KONIQ] |
| Full-reference | compare with a pristine image | needs a reference. Used in tests and for compression checks | SSIM [S-SSIM]; LPIPS [S-LPIPS] |
| Colourfulness | opponent-channel statistics | descriptive only | [S-HASLER] |

**Scientific caution.** "Quality" depends on the task. A photo that is fine for a human viewer
can still fail OCR or colour measurement. **Proposal:** verdicts are per task (capture for
measurement, for OCR, for display), and thresholds are calibrated on gold sets (`05`).

## 3. Geometry

- Feature detection and matching: SIFT [S-LOWE04], ORB [S-ORB] and Shi–Tomasi corners
  [S-SHITOMASI]. These are useful for stitching and alignment, and are not needed in MVP-A.
- Edges and thresholds: Canny [S-CANNY], Otsu [S-OTSU]. MVP-A's quad detection uses Otsu in
  both polarities.
- Robust fitting: RANSAC [S-RANSAC].
- Fiducial markers: ArUco [S-ARUCO].
- Camera calibration: Zhang's planar method [S-ZHANG00].
- Projective geometry, homographies and metric rectification: [S-HZ]. A broad modern textbook
  reference is [S-SZELISKI].

## 4. Colour, texture and material

These are covered in `06_COLOR_TEXTURE_AND_CALIBRATION.md`, with sources [S-SRGB], [S-CIE15],
[S-CIEDE2000], [S-FINLAYSON15], [S-BUCHSBAUM], [S-GIJSENIJ], [S-HARALICK], [S-LBP],
[S-GABOR], [S-DTD] and [S-MINC].

## 5. Learned vision (for later waves)

| Task | Landmark methods (verified) | Note |
|---|---|---|
| Detection | YOLO [S-YOLO]; DETR [S-DETR]; RT-DETR [S-RTDETR] | licences of current implementations differ widely (`08`) |
| Instance segmentation | Mask R-CNN [S-MASKRCNN] | |
| Promptable segmentation | Segment Anything [S-SAM]; SAM 2 [S-SAM2] | Apache-2.0 weights for SAM/SAM 2 |
| Self-supervised features | DINO [S-DINO]; DINOv2 [S-DINOV2] | DINOv2 weights Apache-2.0 |
| Image–text embeddings | CLIP [S-CLIP]; SigLIP [S-SIGLIP] | SigLIP 2 weights Apache-2.0 |
| Approximate nearest neighbours | FAISS [S-FAISS]; HNSW [S-HNSW] | |
| Benchmarks | ImageNet [S-IMAGENET]; COCO [S-COCO]; robustness ImageNet-C [S-IMAGENETC] | dataset terms in `05` |

## 6. Text in images

| Topic | Sources |
|---|---|
| Classical OCR engine design | Tesseract [S-TESS] |
| Line recognition with CTC | CRNN [S-CRNN] |
| Text detection | CRAFT [S-CRAFT] |
| Practical lightweight OCR systems | PP-OCR [S-PPOCR] |
| Transformer OCR | TrOCR [S-TROCR] |
| Document understanding | Donut [S-DONUT]; LayoutLMv3 [S-LAYOUTLMV3]; LayoutParser [S-LAYOUTPARSER] |
| Layout datasets | PubLayNet [S-PUBLAYNET]; DocLayNet [S-DOCLAYNET] |
| Arabic | KHATT [S-KHATT]; QARI-OCR [S-QARI]; Unicode bidi and normalisation [S-UAX9], [S-UAX15], [S-UNICODE] |

Details are in `07_ARABIC_OCR_AND_DOCUMENTS.md`.

## 7. Data, documentation and safety science

| Topic | Source |
|---|---|
| Label errors in benchmark test sets | Northcutt et al. 2021 [S-NORTHCUTT] |
| Datasheets for datasets; model cards | [S-DATASHEETS]; [S-MODELCARDS] |
| Indirect prompt injection into LLM-integrated applications | Greshake et al. 2023 [S-GRESHAKE] |
| Invisible bidi-control attacks | Boucher & Anderson [S-TROJAN] |
| Measurement uncertainty | GUM [S-GUM] |
| Perceptual hashing | Prior study `04` §1 covers it. The Zauner 2010 thesis could not be confirmed today: **NOT CONFIRMED** |

## 8. Facts vs proposals summary

| # | Scientific fact | Engineering proposal that follows |
|---|---|---|
| 1 | Pixel values are processed, not radiometric [S-RAMANATH] | Colour is "measured" only with chart calibration. Otherwise it is "estimated" |
| 2 | Homography ≠ lens model [S-HZ], [S-ZHANG00] | Length results carry assumptions and uncertainty. Lens calibration comes in a later wave |
| 3 | NR-IQA correlates with MOS only on its training distribution [S-BRISQUE], [S-KONIQ] | Thresholds are task-specific and calibrated on owned gold sets |
| 4 | Bidi text has logical vs visual order [S-UAX9] | OCR returns logical order only |
| 5 | Retrieved text can inject instructions [S-GRESHAKE] | OCR text is marked untrusted |
| 6 | Weights inherit dataset terms (`08` §1) | Licence fields per registered model |

## 9. Bibliography (single source)

Verification column: **CR** = Crossref bibliographic match (title, year); **DOI** = DOI
resolved on Crossref; **AX** = arXiv record found; **PUB** = publisher or standards-body
page title fetched. All checks were made on 2026-12-04.

| Key | Reference | Year | ID | Check |
|---|---|---|---|---|
| S-ARUCO | Garrido-Jurado, S. et al. "Automatic generation and detection of highly reliable fiducial markers under occlusion." *Pattern Recognition* | 2014 | doi:10.1016/j.patcog.2014.01.005 | CR |
| S-BRISQUE | Mittal, A. et al. "No-Reference Image Quality Assessment in the Spatial Domain." *IEEE TIP* | 2012 | doi:10.1109/tip.2012.2214050 | CR |
| S-BUCHSBAUM | Buchsbaum, G. "A spatial processor model for object colour perception." *J. Franklin Institute* | 1980 | doi:10.1016/0016-0032(80)90058-7 | CR |
| S-CANNY | Canny, J. "A Computational Approach to Edge Detection." *IEEE TPAMI* | 1986 | doi:10.1109/tpami.1986.4767851 | CR |
| S-CIE15 | CIE 015:2018 *Colorimetry, 4th Edition* | 2018 | cie.co.at/publications/colorimetry-4th-edition | PUB |
| S-CIEDE2000 | Sharma, G., Wu, W., Dalal, E. N. "The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical observations." *Color Research & Application* 30(1) | 2005 (Crossref "issued" 2004, online first) | doi:10.1002/col.20070 | DOI |
| S-CLIP | Radford, A. et al. "Learning Transferable Visual Models From Natural Language Supervision." ICML 2021 (venue per proceedings; arXiv record) | 2021 | arXiv:2103.00020 | AX |
| S-COCO | Lin, T.-Y. et al. "Microsoft COCO: Common Objects in Context." ECCV (LNCS) | 2014 | doi:10.1007/978-3-319-10602-1_48 | CR |
| S-CRAFT | Baek, Y. et al. "Character Region Awareness for Text Detection." CVPR | 2019 | doi:10.1109/cvpr.2019.00959 | CR |
| S-CRETE | Crété(-Roffet), F. et al. "The blur effect: perception and estimation with a new no-reference perceptual blur metric." *Proc. SPIE* | 2007 | doi:10.1117/12.702790 | CR |
| S-CRNN | Shi, B. et al. "An End-to-End Trainable Neural Network for Image-Based Sequence Recognition…" *IEEE TPAMI* | 2017 | doi:10.1109/tpami.2016.2646371 | CR |
| S-DATASHEETS | Gebru, T. et al. "Datasheets for datasets." *CACM* | 2021 | doi:10.1145/3458723 | DOI |
| S-DETR | Carion, N. et al. "End-to-End Object Detection with Transformers." ECCV (LNCS) | 2020 | doi:10.1007/978-3-030-58452-8_13 | DOI |
| S-DINO | Caron, M. et al. "Emerging Properties in Self-Supervised Vision Transformers." ICCV | 2021 | doi:10.1109/iccv48922.2021.00951 | CR |
| S-DINOV2 | Oquab, M. et al. "DINOv2: Learning Robust Visual Features without Supervision." (TMLR publication not re-checked) | 2023 | arXiv:2304.07193 | AX |
| S-DOCLAYNET | Pfitzmann, B. et al. "DocLayNet: A Large Human-Annotated Dataset for Document-Layout Segmentation." KDD | 2022 | doi:10.1145/3534678.3539043 | CR |
| S-DONUT | Kim, G. et al. "OCR-Free Document Understanding Transformer." ECCV (LNCS) | 2022 | doi:10.1007/978-3-031-19815-1_29 | DOI |
| S-DTD | Cimpoi, M. et al. "Describing Textures in the Wild." CVPR | 2014 | doi:10.1109/cvpr.2014.461 | CR |
| S-FAISS | Johnson, J., Douze, M., Jégou, H. "Billion-Scale Similarity Search with GPUs." *IEEE Trans. Big Data* | 2021 | doi:10.1109/tbdata.2019.2921572 | CR |
| S-FINLAYSON15 | Finlayson, G. D. et al. "Color Correction Using Root-Polynomial Regression." *IEEE TIP* | 2015 | doi:10.1109/tip.2015.2405336 | CR |
| S-GABOR | Manjunath, B. S., Ma, W. Y. "Texture features for browsing and retrieval of image data." *IEEE TPAMI* | 1996 | doi:10.1109/34.531803 | CR |
| S-GIJSENIJ | Gijsenij, A. et al. "Computational Color Constancy: Survey and Experiments." *IEEE TIP* | 2011 | doi:10.1109/tip.2011.2118224 | CR |
| S-GRESHAKE | Greshake, K. et al. "Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection." AISec '23 | 2023 | doi:10.1145/3605764.3623985 | CR |
| S-GUM | JCGM 100:2008 *Evaluation of measurement data — Guide to the expression of uncertainty in measurement* | 2008 | bipm.org JCGM publications | PUB |
| S-HARALICK | Haralick, R. M. et al. "Textural Features for Image Classification." *IEEE Trans. SMC* | 1973 | doi:10.1109/tsmc.1973.4309314 | CR |
| S-HASLER | Hasler, D., Süsstrunk, S. "Measuring colorfulness in natural images." *Proc. SPIE* | 2003 | doi:10.1117/12.477378 | CR |
| S-HNSW | Malkov, Y. A., Yashunin, D. A. "Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs." *IEEE TPAMI* | 2020 | doi:10.1109/tpami.2018.2889473 | CR |
| S-HZ | Hartley, R., Zisserman, A. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press | 2004 | doi:10.1017/CBO9780511811685 | DOI |
| S-IMAGENET | Deng, J. et al. "ImageNet: A large-scale hierarchical image database." CVPR | 2009 | doi:10.1109/cvpr.2009.5206848 | CR |
| S-IMAGENETC | Hendrycks, D., Dietterich, T. "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations." (ICLR 2019 per arXiv record; venue not re-checked) | 2019 | arXiv:1903.12261 | AX |
| S-IMMERKAER | Immerkær, J. "Fast Noise Variance Estimation." *CVIU* | 1996 | doi:10.1006/cviu.1996.0060 | CR |
| S-ISO12233 | ISO 12233 *Photography — Electronic still picture imaging — Resolution and spatial frequency responses* (current edition: **NOT CONFIRMED** — iso.org blocked automated fetch) | — | iso.org | NOT CONFIRMED (edition) |
| S-KHATT | Mahmoud, S. A. et al. "KHATT: An open Arabic offline handwritten text database." *Pattern Recognition* | 2014 | doi:10.1016/j.patcog.2013.08.009 | CR |
| S-IFNENIT | Pechwitz, M. et al. "IFN/ENIT — database of handwritten Arabic words." CIFED | 2002 | — | **NOT CONFIRMED** (no Crossref record) |
| S-KONIQ | Hosu, V. et al. "KonIQ-10k: An Ecologically Valid Database for Deep Learning of Blind Image Quality Assessment." *IEEE TIP* | 2020 | doi:10.1109/tip.2020.2967829 | CR |
| S-LAYOUTLMV3 | Huang, Y. et al. "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking." ACM MM | 2022 | doi:10.1145/3503161.3548112 | CR |
| S-LAYOUTPARSER | Shen, Z. et al. "LayoutParser: A Unified Toolkit for Deep Learning Based Document Image Analysis." ICDAR (LNCS) | 2021 | doi:10.1007/978-3-030-86549-8_9 | CR |
| S-LBP | Ojala, T., Pietikäinen, M., Mäenpää, T. "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns." *IEEE TPAMI* | 2002 | doi:10.1109/tpami.2002.1017623 | CR |
| S-LOWE04 | Lowe, D. G. "Distinctive Image Features from Scale-Invariant Keypoints." *IJCV* | 2004 | doi:10.1023/b:visi.0000029664.99615.94 | CR |
| S-LPIPS | Zhang, R. et al. "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric." CVPR | 2018 | doi:10.1109/cvpr.2018.00068 | CR |
| S-MASKRCNN | He, K. et al. "Mask R-CNN." ICCV | 2017 | doi:10.1109/iccv.2017.322 | CR |
| S-MINC | Bell, S. et al. "Material recognition in the wild with the Materials in Context Database." CVPR | 2015 | doi:10.1109/cvpr.2015.7298970 | CR |
| S-MODELCARDS | Mitchell, M. et al. "Model Cards for Model Reporting." FAT* | 2019 | doi:10.1145/3287560.3287596 | CR |
| S-MUSIQ | Ke, J. et al. "MUSIQ: Multi-scale Image Quality Transformer." ICCV | 2021 | doi:10.1109/iccv48922.2021.00510 | CR |
| S-NIMA | Talebi, H., Milanfar, P. "NIMA: Neural Image Assessment." *IEEE TIP* | 2018 | doi:10.1109/tip.2018.2831899 | CR |
| S-NIQE | Mittal, A. et al. "Making a 'Completely Blind' Image Quality Analyzer." *IEEE SPL* | 2013 | doi:10.1109/lsp.2012.2227726 | CR |
| S-NORTHCUTT | Northcutt, C. G. et al. "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks." NeurIPS 2021 Datasets & Benchmarks (journal_ref on arXiv) | 2021 | arXiv:2103.14749 | AX |
| S-ORB | Rublee, E. et al. "ORB: An efficient alternative to SIFT or SURF." ICCV | 2011 | doi:10.1109/iccv.2011.6126544 | CR |
| S-OTSU | Otsu, N. "A Threshold Selection Method from Gray-Level Histograms." *IEEE Trans. SMC* | 1979 | doi:10.1109/tsmc.1979.4310076 | CR |
| S-PECH | Pech-Pacheco, J. L. et al. "Diatom autofocusing in brightfield microscopy: a comparative study." ICPR | 2000 | doi:10.1109/icpr.2000.903548 | DOI |
| S-PERTUZ | Pertuz, S. et al. "Analysis of focus measure operators for shape-from-focus." *Pattern Recognition* | 2013 | doi:10.1016/j.patcog.2012.11.011 | CR |
| S-PPOCR | Du, Y. et al. "PP-OCR: A Practical Ultra Lightweight OCR System." arXiv | 2020 | arXiv:2009.09941 | AX |
| S-PUBLAYNET | Zhong, X. et al. "PubLayNet: Largest Dataset Ever for Document Layout Analysis." ICDAR | 2019 | doi:10.1109/icdar.2019.00166 | CR |
| S-QARI | Wasfy, A. et al. "QARI-OCR: High-Fidelity Arabic Text Recognition through Multimodal Large Language Model Adaptation." arXiv | 2025 | arXiv:2506.02295 | AX |
| S-RAMANATH | Ramanath, R. et al. "Color image processing pipeline." *IEEE Signal Processing Magazine* | 2005 | doi:10.1109/msp.2005.1407713 | CR |
| S-RANSAC | Fischler, M. A., Bolles, R. C. "Random Sample Consensus…" *CACM* | 1981 | doi:10.1145/358669.358692 | CR |
| S-RTDETR | Zhao, Y. et al. "DETRs Beat YOLOs on Real-time Object Detection." CVPR | 2024 | doi:10.1109/cvpr52733.2024.01605 | CR |
| S-SAM | Kirillov, A. et al. "Segment Anything." ICCV | 2023 | doi:10.1109/iccv51070.2023.00371 | CR |
| S-SAM2 | Ravi, N. et al. "SAM 2: Segment Anything in Images and Videos." (ICLR 2025 publication not re-checked) | 2024 | arXiv:2408.00714 | AX |
| S-SHITOMASI | Shi, J., Tomasi, C. "Good Features to Track." CVPR | 1994 | doi:10.1109/cvpr.1994.323794 | CR |
| S-SIGLIP | Zhai, X. et al. "Sigmoid Loss for Language Image Pre-Training." ICCV | 2023 | doi:10.1109/iccv51070.2023.01100 | CR |
| S-SRGB | IEC 61966-2-1:1999 *Multimedia systems and equipment — Colour measurement and management — Default RGB colour space — sRGB* | 1999 | webstore.iec.ch/en/publication/6169 | PUB |
| S-SSIM | Wang, Z. et al. "Image quality assessment: from error visibility to structural similarity." *IEEE TIP* | 2004 | doi:10.1109/tip.2003.819861 | CR |
| S-SZELISKI | Szeliski, R. *Computer Vision: Algorithms and Applications*, 2nd ed. Springer | 2022 | doi:10.1007/978-3-030-34372-9 | DOI |
| S-TESS | Smith, R. "An Overview of the Tesseract OCR Engine." ICDAR | 2007 | doi:10.1109/icdar.2007.4376991 | CR |
| S-TROCR | Li, M. et al. "TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models." AAAI | 2023 | doi:10.1609/aaai.v37i11.26538 | CR |
| S-TROJAN | Boucher, N., Anderson, R. "Trojan Source: Invisible Vulnerabilities." arXiv 2021; to appear at USENIX Security 2023 (per arXiv record) | 2021 | arXiv:2111.00169 | AX |
| S-UAX9 | Unicode Standard Annex #9, *Unicode Bidirectional Algorithm* | current | unicode.org/reports/tr9 | PUB |
| S-UAX15 | Unicode Standard Annex #15, *Unicode Normalization Forms* | current | unicode.org/reports/tr15 | PUB |
| S-UNICODE | The Unicode Standard, code charts (Arabic block U+0600–06FF; presentation forms U+FB50–FDFF, U+FE70–FEFF) | current | unicode.org/charts | PUB (code-point ranges not re-fetched today) |
| S-YOLO | Redmon, J. et al. "You Only Look Once: Unified, Real-Time Object Detection." CVPR | 2016 | doi:10.1109/cvpr.2016.91 | CR |
| S-ZHANG00 | Zhang, Z. "A Flexible New Technique for Camera Calibration." *IEEE TPAMI* | 2000 | doi:10.1109/34.888718 | CR |

Software citations used in `03` (verified): NumPy (Harris et al., *Nature* 2020,
doi:10.1038/s41586-020-2649-2), SciPy 1.0 (Virtanen et al., *Nature Methods* 2020,
doi:10.1038/s41592-019-0686-2), scikit-image (van der Walt et al., *PeerJ* 2014,
doi:10.7717/peerj.453), PyTorch (Paszke et al. 2019, arXiv:1912.01703), Albumentations
(Buslaev et al., *Information* 2020, doi:10.3390/info11020125), VIPS (Cupitt & Martinez,
*Proc. SPIE* 1996, doi:10.1117/12.233043).

Not confirmed and not relied on: Zauner 2010 (perceptual hashing thesis), Burns 2000
(slanted-edge MTF, PICS), IFN/ENIT 2002 (CIFED), and the Shafer 1985 dichromatic model, which
was not checked.
