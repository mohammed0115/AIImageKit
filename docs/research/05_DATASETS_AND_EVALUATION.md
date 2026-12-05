# 05 — Datasets and Evaluation

| Field | Value |
|---|---|
| Date | 2026-12-04 |
| Status | RESEARCH and PROPOSAL. No dataset is downloaded or bundled by this work |
| Rule | Public datasets are used only for **research comparison**, and only when their terms allow it. Evidence and test fixtures in git are **synthetic** (MVP-A practice). Real photos stay local in a git-ignored folder |

## 1. Evaluation principles (from the AIDatasetKit independent review, applied)

1. **Independent oracles.** A capability is validated against an oracle that does not share
   code with it: analytic truth (synthetic scenes), a reference library (colour-science,
   scikit-image, OpenCV as a second implementation), or human labels. AIDatasetKit's real-world
   plan required an oracle per case. A case without one is "functional testing only".
2. **Count sources, not files.** Several cases from one source count as workloads, not as
   separate datasets.
3. **Verify every licence at the source** and record the URL and date (AIDatasetKit found 0 of
   100 proposed licences verified). §3 below does this for the image datasets.
4. **Hardware and peak RSS are recorded per evaluation run** (see `docs/cto/BENCHMARK_STRATEGY.md`).
5. **Synthetic results are never reported as real-world results.** MVP-A already follows this:
   "No result in this repository is claimed on real photos until such a run is recorded".

## 2. Metrics by capability group

| Group | Metric | Oracle |
|---|---|---|
| Loading/safety | refusal correctness on a corpus of bombs, truncations, format confusions; zero escaped non-library exceptions | hand-built files, fuzzing |
| Quality (blur, exposure, glare, noise) | agreement with ground-truth degradation (monotonicity in σ, exact clipped fractions); on real photos, balanced accuracy and ROC-AUC vs human pass/fail labels | synthetic degradation; human labels |
| No-reference IQA (later) | SROCC/PLCC vs MOS | KonIQ-10k [S-KONIQ] for research only (terms [UNVERIFIED]) |
| Geometry | corner/reprojection error (px), rectification residual, scale error (%) | rendered scenes with known homography; printed targets measured by calliper |
| Physical measurement | error vs reference length, coverage of the stated uncertainty interval (target: ≥ 95 % of cases inside k=2 interval) | reference objects |
| Colour | ΔE00 mean/max after calibration, leave-one-out ΔE | synthetic charts; spectrophotometer readings (owner, AII-OD-14) |
| Texture | classification accuracy / retrieval mAP on texture sets | DTD [S-DTD] (research terms) |
| OCR | CER/WER on logical-order NFC text; detection P/R at IoU 0.5 | owned Arabic/English gold set (`07` §6) |
| Detection/segmentation | COCO-style mAP, mask IoU | COCO val [S-COCO] (annotations CC BY 4.0; images under Flickr terms) |
| Similarity | recall@k, mAP on near-duplicate sets | synthetic transforms of permissive images (crop, JPEG, resize) |
| Dataset audit | precision/recall of injected issues (duplicates, corrupt files, blur, extreme exposure, label noise) | injected-issue folders; label errors per Northcutt et al. 2021 [S-NORTHCUTT] |
| Robustness | metric degradation under corruptions | ImageNet-C protocol [S-IMAGENETC] applied to our own images |

## 3. Dataset licences (verified 2026-12-04 unless marked)

| Dataset | Images | Annotations | Commercial reading | Source |
|---|---|---|---|---|
| COCO | "The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use" | CC BY 4.0 | annotations allowed with attribution; images per-image Flickr terms → research evaluation only | cocodataset.org terms of use (raw `dataset/termsofuse.htm`) |
| Open Images V7 | "listed as having a CC BY 2.0" licence (per image, as listed) | CC BY 4.0 (Google LLC) | allowed with attribution, but image licence listings are as provided by uploaders | storage.googleapis.com/openimages/web/factsfigures_v7.html |
| PubLayNet | PubMed Central OA subset (commercial use collection) | CDLA-Permissive-1.0 | allowed with notice | github.com/ibm-aur-nlp/PubLayNet LICENSE.md |
| DocLayNet | as distributed | CDLA-Permissive-1.0 | allowed with notice | github.com/DS4SD/DocLayNet LICENSE |
| DTD | "made available to the computer vision community for research purposes" | same | research only | robots.ox.ac.uk/~vgg/data/dtd |
| ImageNet | fetch failed today [UNVERIFIED]; timm and torchvision READMEs describe ImageNet terms as non-commercial research (per `08` §3) | — | treat as non-commercial | image-net.org |
| KonIQ-10k, KADID-10k, SPAQ, TID2013 | [UNVERIFIED] | — | treat as research-only until checked | — |
| KHATT [S-KHATT], IFN/ENIT | access by request/agreement [UNVERIFIED today] | — | treat as research-only | — |
| MINC [S-MINC] | [UNVERIFIED] | — | research-only until checked | — |
| LAION-5B | not used; web-scraped data with documented takedown history (prior study `04`) [UNVERIFIED today] | — | excluded | — |

**Consequence.** Shipped thresholds and any fine-tuned weights must come from **owned or
permissively licensed** data. This needs an owner-led gold-set programme (AII-OD-10, AII-OD-15).

## 4. Proposed gold sets (owner-provided or synthetic)

| ID | Content | Size target | Labels | Privacy |
|---|---|---|---|---|
| GS-Q | phone photos of flat samples and general scenes with human pass/fail per check | ≥ 300 images, ≥ 3 devices | 2 annotators, adjudicated | no faces/plates, or redacted |
| GS-G | printed marker boards + rulers at known poses | ≥ 60 scenes | calliper/known geometry | none |
| GS-C | ColorChecker-type chart under ≥ 4 illuminants | ≥ 40 captures | spectrophotometer Lab (owner) | none |
| GS-OCR | Arabic, English and mixed documents (printed, photographed) | ≥ 200 lines per stratum | double transcription | synthetic or cleared documents only |
| GS-DUP | near-duplicate families from permissive images | ≥ 1 000 images | generated transforms | none |

Each gold set gets a datasheet [S-DATASHEETS]. Each released model card [S-MODELCARDS] cites
the gold-set version it was measured on.

## 5. Statistical reporting

- Report 95 % bootstrap confidence intervals for proportions and means. Never quote a single
  number without n.
- Choose thresholds on a calibration split and report them on a held-out split.
- When comparing engines (e.g. OCR), use paired tests on the same images. Report effect sizes,
  not only p-values.
