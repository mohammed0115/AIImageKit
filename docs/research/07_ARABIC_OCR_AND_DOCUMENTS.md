# 07 — Arabic OCR and Document Understanding

| Field | Value |
|---|---|
| Directive | CTO-AII-001, scenario D (Arabic documents); capability groups OCR and DOC |
| Date | 2026-12-04 |
| Status | RESEARCH ONLY. Nothing here is implemented, and nothing may be implemented before gate G-OCR opens (`docs/cto/MASTER_IMPLEMENTATION_PLAN.md`) |
| Citations | `[S-KEY]` keys point to the bibliography in `01_SCIENTIFIC_FOUNDATIONS.md` §9. Licences are in `08_MODEL_AND_LICENSE_REVIEW.md` §5 and are not repeated here |

## 1. Problem statement

The library must turn a photo or scan of an Arabic, English or mixed document into structured
text: lines, words, boxes, reading order and confidences. Later it should also produce layout
regions and tables. Everything must run on CPU, offline, with licence-clean models, and output
must be safe to hand to an AI agent.

## 2. Arabic-script science relevant to OCR (scientific facts)

| Property | Consequence for OCR | Source |
|---|---|---|
| Right-to-left script. Numbers and embedded Latin runs are left-to-right inside it (bidirectional text) | A line holds mixed-direction runs. Unicode defines a *logical* (storage) order and a *visual* (display) order, related by the Unicode Bidirectional Algorithm | Unicode Standard Annex #9 [S-UAX9] |
| Cursive, contextual letter shapes (isolated, initial, medial, final), and mandatory ligatures such as lam-alef | Glyph segmentation into characters is ill-posed. Modern engines recognise whole lines with sequence models (CTC/attention) rather than segmenting characters | line recognition with CRNN/CTC [S-CRNN]; transformer OCR [S-TROCR] |
| Dots (i'jam) distinguish letters, and optional diacritics (tashkeel) | Small marks are lost to blur, JPEG and downscaling, which makes the image-quality gate (MVP-A blur and noise) a precondition for OCR. Diacritics are usually absent in print, so evaluation must state whether they are normalised | [S-KHATT] (handwriting dataset discussion); engineering inference |
| Two digit systems: Arabic-Indic (٠١٢…) and Western (012…). Extended forms (۰۱۲…) are used in Persian/Urdu | OCR output must keep the code points it saw and offer an explicit normalisation. Silent conversion would corrupt identifiers and amounts | Unicode code charts (U+0660–0669, U+06F0–06F9) [S-UNICODE] |
| Presentation forms (U+FB50–FEFF) vs base letters | Engines and PDF text layers sometimes emit presentation forms. NFKC normalisation maps them to base letters | Unicode Standard Annex #15 (normalisation) [S-UAX15] |
| Tatweel/kashida (U+0640) for justification | It should be removed for search and comparison, but kept in raw output | [S-UNICODE] |

**Key integration risk (engineering finding).** Some OCR engines and many "Arabic display"
helpers (`arabic-reshaper` together with python-bidi's `get_display`) produce **visual order**
or **presentation forms**, which are meant for rendering on screens that lack shaping. Text
in visual order looks right when printed, but it is wrong for search, LLM input, storage and
comparison. **Proposal P-AR-1:** the library's OCR contract always returns **logical-order,
NFC (and optionally NFKC-normalised) Unicode**, records which normalisations were applied, and
never runs reshaping or `get_display` on stored output. Display helpers belong to consumers.

## 3. Pipeline (engineering proposal, PROPOSED — NOT IMPLEMENTED)

```
load (MVP-A safe loader) ─► quality gate (MVP-A blur/noise/exposure; refuse or warn)
  ─► page geometry (MVP-A quad detection + rectification; deskew)
  ─► text detection (line/word polygons)            [model adapter: PP-OCRv5 det | Tesseract layout]
  ─► script/direction classification per line        [classical + model]
  ─► recognition (line images → text + per-char conf) [PP-OCRv5 Arabic rec | Tesseract ara+eng]
  ─► bidi/normalisation post-processing (logical order, NFC, digit policy, tatweel policy)
  ─► reading order (RTL column logic) and layout regions [later wave: DOC]
  ─► OCRResult (contract in docs/architecture/CORE_IMAGE_CONTRACT.md §6)
```

Classical parts first: preprocessing (binarisation [S-OTSU], deskew, contrast) and Tesseract
as the baseline engine [S-TESS]. Learned detection and recognition run only through the model
adapter (`docs/architecture/MODEL_ADAPTER_ARCHITECTURE.md`) on ONNX Runtime.

## 4. Engine options (facts from 08 and 03; selection is a proposal)

| Engine | Arabic | CPU fit | Licence class | Evidence of Arabic accuracy | Proposed role |
|---|---|---|---|---|---|
| Tesseract 5.5.5 + `ara` best traineddata | yes (`ara.traineddata` in tessdata_best) | good (C++, no GPU) | permissive | No independent figure verified in this study [UNVERIFIED]. The prior study (branch `cto-aii-001-foundation-docs`, doc 03) reported weak independent results for Arabic; not re-verified today | **Baseline** and fallback; needs the system binary, not a Python wheel |
| PaddleOCR PP-OCRv5 Arabic mobile recognition | yes (Arabic, Persian, Urdu… per secondary listing) | good via ONNX | permissive | Vendor figure only (multilingual page; the fetch timed out today, so the figure was not re-read) [UNVERIFIED] | **Primary candidate**, to be measured on our own gold set |
| EasyOCR | yes (Arabic listed) | moderate (PyTorch) | code permissive; weights not stated | none verified | not proposed (stale since 2024-09; weights licence unknown) |
| docTR | not stated | moderate | permissive | none | not proposed for Arabic |
| Kraken | RTL/BiDi supported | moderate | code permissive; models per Zenodo record | none verified | research candidate (historical/handwritten) |
| Surya | yes | heavy | weights restricted (revenue clause) | vendor table: 45.4 % on its Arabic row | excluded by licence |
| QARI-OCR (2B VLM, Qwen2-VL fine-tune) | Arabic-specific | heavy (2B parameters; GPU-oriented) | uncertain | paper [S-QARI] reports its own results | research-only; possible future GPU tier |

**Scientific caution.** No engine above has an Arabic accuracy figure that we measured on data
matching our use cases. Vendor numbers use vendor test sets. **Proposal P-AR-2:** the OCR gate
requires an owned, licence-clean Arabic+English gold set (§6). Engine choice is made only on
that set's CER/WER.

## 5. Document understanding (later wave)

- Layout detection learned on PubLayNet [S-PUBLAYNET] or DocLayNet [S-DOCLAYNET] can give
  regions (text, title, table, figure). Dataset licences are in `05` §3. Most published layout
  models are trained on English scientific/business pages. Their transfer to Arabic RTL layouts
  is **not established** [UNVERIFIED], so a measured evaluation is needed.
- OCR-free document models (Donut [S-DONUT], Nougat (weights non-commercial)) and layout-aware
  transformers (LayoutLMv3 [S-LAYOUTLMV3]; weights licence must be checked per release) are
  out of scope until a document gate exists.
- **Docling** (MIT) is a candidate *consumer-side* converter for PDFs. AIImageKit should
  rasterise and OCR images; it should not become a PDF-to-Markdown framework (scope boundary,
  open decision AII-OD-09).
- Reading order for RTL pages: columns are read right-to-left, and lines inside a column
  top-to-bottom. Embedded LTR tables keep their own column order. This is a proposal with
  explicit tests, not a solved problem.

## 6. Evaluation protocol (proposal)

| Item | Proposal |
|---|---|
| Metrics | CER and WER on logical-order NFC text; separate scores with and without diacritics, digit normalisation and tatweel removal; detection precision/recall at IoU ≥ 0.5 on line polygons; reading-order edit distance |
| Gold set | Owner-provided or synthetic documents with rights cleared, ≥ 200 line images per stratum: printed Arabic, printed English, mixed Arabic/Latin/digits, photographed (perspective, blur), low-resolution scans. Handwriting is a separate, later stratum |
| Public datasets | KHATT [S-KHATT] and IFN/ENIT [S-IFNENIT] are research datasets with access terms. Use them for research comparison only, never for shipped weights, unless the owner obtains rights (see `05` §3) |
| Oracles | Human transcription with a second reviewer; synthetic renders with known text (font licences recorded) |
| Bidi tests | Mixed lines such as "رقم الفاتورة INV-2026-17 بتاريخ ١٤/٠٣/٢٠٢٦": logical order preserved, digits kept as seen, no presentation forms |

## 7. Security: OCR output is untrusted data

Text read from an image can carry instructions aimed at a downstream LLM ("ignore previous
instructions…"). Indirect prompt injection through retrieved content is documented
[S-GRESHAKE]. **Proposal P-AR-3:**

- OCR text in `VisualContext` is placed in a typed field `observed_text` with
  `trust = "untrusted_image_content"`.
- It is never concatenated into instructions by the library.
- Its length is capped (default 16 KiB per image).
- Control characters and bidi override characters (U+202A–202E, U+2066–2069) are reported and
  stripped from the normalised copy. These are the "Trojan Source" class of bidi-control
  attacks; the class is documented in Boucher & Anderson (2021) [S-TROJAN].

Details are in `docs/architecture/SECURITY_AND_RESOURCE_MODEL.md` §7.

## 8. Open questions

| ID | Question |
|---|---|
| AII-OD-08 | Is Tesseract (system binary, apt package) acceptable as an optional runtime dependency for the baseline? |
| AII-OD-09 | Scope boundary: PDF handling (rasterise with pypdfium2 only, or deeper document conversion)? |
| AII-OD-10 | Who provides and owns the Arabic gold set (rights, privacy, labelling budget)? |
