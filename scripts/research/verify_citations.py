"""Verify bibliography entries against the Crossref works API (dblp returned HTTP 202 on 2026-12-04) (title, authors, venue, year, DOI).
Read-only, stdlib only. Usage: python -I scripts/research/verify_citations.py OUT.json
Each entry: key, query, expected year. A row is CONFIRMED when dblp returns a hit whose year
matches and whose title contains the expected title fragment (case-insensitive)."""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request

E = [  # key, dblp query, title fragment, year
 ("LOWE04","Distinctive Image Features from Scale-Invariant Keypoints Lowe","scale-invariant keypoints",2004),
 ("ORB","ORB: An efficient alternative to SIFT or SURF","alternative to sift",2011),
 ("RANSAC","Random Sample Consensus Fischler Bolles","random sample consensus",1981),
 ("ZHANG00","A Flexible New Technique for Camera Calibration","camera calibration",2000),
 ("ARUCO","Automatic generation and detection of highly reliable fiducial markers under occlusion","fiducial markers",2014),
 ("CANNY","A Computational Approach to Edge Detection Canny","edge detection",1986),
 ("OTSU","A Threshold Selection Method from Gray-Level Histograms","threshold selection",1979),
 ("PERTUZ","Analysis of focus measure operators for shape-from-focus","focus measure",2013),
 ("CRETE","The blur effect: perception and estimation with a new no-reference perceptual blur metric","blur effect",2007),
 ("IMMERKAER","Fast Noise Variance Estimation Immerkaer","noise variance",1996),
 ("BRISQUE","No-Reference Image Quality Assessment in the Spatial Domain","spatial domain",2012),
 ("NIQE","Making a Completely Blind Image Quality Analyzer","completely blind",2013),
 ("SSIM","Image quality assessment: from error visibility to structural similarity","structural similarity",2004),
 ("LPIPS","The Unreasonable Effectiveness of Deep Features as a Perceptual Metric","unreasonable effectiveness",2018),
 ("CIEDE2000","The CIEDE2000 color-difference formula: Implementation notes Sharma","ciede2000",2005),
 ("GIJSENIJ","Computational Color Constancy: Survey and Experiments","color constancy",2011),
 ("FINLAYSON15","Color Correction Using Root-Polynomial Regression","root-polynomial",2015),
 ("HASLER","Measuring colorfulness in natural images","colorfulness",2003),
 ("HARALICK","Textural Features for Image Classification Haralick","textural features",1973),
 ("LBP","Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns","local binary patterns",2002),
 ("GABOR","Texture Features for Browsing and Retrieval of Image Data Manjunath","texture features for browsing",1996),
 ("DTD","Describing Textures in the Wild","describing textures",2014),
 ("MINC","Material recognition in the wild with the Materials in Context Database","materials in context",2015),
 ("TESS","An Overview of the Tesseract OCR Engine","tesseract",2007),
 ("CRNN","An End-to-End Trainable Neural Network for Image-Based Sequence Recognition","sequence recognition",2017),
 ("CRAFT","Character Region Awareness for Text Detection","character region awareness",2019),
 ("PPOCR","PP-OCR: A Practical Ultra Lightweight OCR System","pp-ocr",2020),
 ("TROCR","TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models","trocr",2023),
 ("DONUT","OCR-free Document Understanding Transformer","ocr-free document understanding",2022),
 ("LAYOUTLMV3","LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking","layoutlmv3",2022),
 ("PUBLAYNET","PubLayNet: Largest Dataset Ever for Document Layout Analysis","publaynet",2019),
 ("DOCLAYNET","DocLayNet: A Large Human-Annotated Dataset for Document-Layout Segmentation","doclaynet",2022),
 ("YOLO","You Only Look Once: Unified, Real-Time Object Detection","you only look once",2016),
 ("MASKRCNN","Mask R-CNN He Gkioxari Dollar Girshick","mask r-cnn",2017),
 ("DETR","End-to-End Object Detection with Transformers","object detection with transformers",2020),
 ("RTDETR","DETRs Beat YOLOs on Real-time Object Detection","detrs beat yolos",2024),
 ("SAM","Segment Anything Kirillov","segment anything",2023),
 ("SAM2","SAM 2: Segment Anything in Images and Videos","sam 2",2025),
 ("CLIP","Learning Transferable Visual Models From Natural Language Supervision","transferable visual models",2021),
 ("DINO","Emerging Properties in Self-Supervised Vision Transformers","emerging properties",2021),
 ("DINOV2","DINOv2: Learning Robust Visual Features without Supervision","dinov2",2024),
 ("SIGLIP","Sigmoid Loss for Language Image Pre-Training","sigmoid loss",2023),
 ("FAISS","Billion-Scale Similarity Search with GPUs","billion-scale",2021),
 ("HNSW","Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs","hierarchical navigable small world",2020),
 ("COCO","Microsoft COCO: Common Objects in Context","common objects in context",2014),
 ("IMAGENET","ImageNet: A large-scale hierarchical image database","imagenet",2009),
 ("IMAGENETC","Benchmarking Neural Network Robustness to Common Corruptions and Perturbations","common corruptions",2019),
 ("NORTHCUTT","Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks","pervasive label errors",2021),
 ("DATASHEETS","Datasheets for datasets","datasheets for datasets",2021),
 ("MODELCARDS","Model Cards for Model Reporting","model cards",2019),
 ("GRESHAKE","Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection","indirect prompt injection",2023),
 ("NIMA","NIMA: Neural Image Assessment","nima",2018),
 ("MUSIQ","MUSIQ: Multi-scale Image Quality Transformer","musiq",2021),
 ("KONIQ","KonIQ-10k: An Ecologically Valid Database for Deep Learning of Blind Image Quality Assessment","koniq-10k",2020),
 ("LAYOUTPARSER","LayoutParser: A Unified Toolkit for Deep Learning Based Document Image Analysis","layoutparser",2021),
 ("ALBUMENTATIONS","Albumentations: Fast and Flexible Image Augmentations","albumentations",2020),
 ("SKIMAGE","scikit-image: image processing in Python","scikit-image",2014),
 ("NUMPY","Array programming with NumPy","array programming",2020),
 ("SCIPY","SciPy 1.0: fundamental algorithms for scientific computing in Python","scipy 1.0",2020),
 ("PYTORCH","PyTorch: An Imperative Style, High-Performance Deep Learning Library","imperative style",2019),
 ("KHATT","KHATT: An open Arabic offline handwritten text database","khatt",2014),
 ("SHITOMASI","Good Features to Track Shi Tomasi","good features to track",1994),
 ("TROJAN","Trojan Source: Invisible Vulnerabilities","trojan source",2023),
 ("QARI","QARI-OCR: High-Fidelity Arabic Text Recognition through Multimodal Large Language Model Adaptation","qari-ocr",2025),
 ("PECH","Diatom autofocusing in brightfield microscopy: a comparative study","diatom autofocusing",2000),
 ("BUCHSBAUM","A spatial processor model for object colour perception","spatial processor model",1980),
 ("IFNENIT","IFN/ENIT database of handwritten Arabic words","ifn/enit",2002),
 ("ZAUNER","Implementation and Benchmarking of Perceptual Image Hash Functions","perceptual image hash",2010),
 ("VIPS","VIPS: an image processing system for large images","vips",1996),
 ("RAMANATH","Color image processing pipeline Ramanath","color image processing pipeline",2005),
 ("BURNS","Slanted-Edge MTF for Digital Camera and Scanner Analysis","slanted-edge",2000),
]


def q(query: str) -> list[dict[str, object]]:
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(
        {"query.bibliographic": query, "rows": 5,
         "select": "title,author,container-title,issued,DOI,type"})
    req = urllib.request.Request(url, headers={"User-Agent": "aiimagekit-research-citation-check/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
                items = json.load(r)["message"]["items"]
            out = []
            for it in items:
                a = it.get("author", [])
                out.append({"title": (it.get("title") or [""])[0],
                            "authors": {"author": [{"text": (x.get("given", "") + " " + x.get("family", "")).strip()} for x in a]},
                            "venue": (it.get("container-title") or [""])[0] or it.get("type"),
                            "year": str((it.get("issued", {}).get("date-parts") or [[0]])[0][0] or 0),
                            "doi": it.get("DOI")})
            return out
        except Exception:
            time.sleep(3 + 3 * attempt)
    raise RuntimeError("network")


def authors(info: dict[str, object]) -> str:
    a = info.get("authors", {}).get("author", [])  # type: ignore[union-attr]
    a = a if isinstance(a, list) else [a]
    names = [x["text"] if isinstance(x, dict) else str(x) for x in a]
    return (names[0] if names else "?") + (" et al." if len(names) > 2 else (" & " + names[1] if len(names) == 2 else ""))


def main() -> None:
    rows = []
    for key, query, frag, year in E:
        try:
            hits = q(query)
        except RuntimeError:
            rows.append({"key": key, "status": "NETWORK_ERROR"})
            continue
        best = None
        for h in hits:
            if frag.lower() in str(h.get("title", "")).lower():
                if best is None or abs(int(h.get("year", 0)) - year) < abs(int(best.get("year", 0)) - year):
                    best = h
        if best is None:
            rows.append({"key": key, "status": "NOT_FOUND", "query": query})
        else:
            rows.append({"key": key, "status": "CONFIRMED" if int(best["year"]) == year else "YEAR_DIFFERS",
                         "title": best.get("title"), "authors": authors(best), "venue": best.get("venue"),
                         "year": best.get("year"), "doi": best.get("doi"), "url": best.get("ee") or best.get("url")})
        time.sleep(1.0)
    json.dump({"accessed": time.strftime("%Y-%m-%d"), "source": "https://api.crossref.org/works",
               "rows": rows}, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
