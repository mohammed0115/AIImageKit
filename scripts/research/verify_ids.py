"""Second-pass check of specific DOIs (Crossref /works/<doi>) and arXiv ids (export.arxiv.org).
Usage: python -I scripts/research/verify_ids.py OUT.json"""
from __future__ import annotations
import json, re, sys, time, urllib.request

DOIS = {"NUMPY": "10.1038/s41586-020-2649-2", "SCIPY": "10.1038/s41592-019-0686-2",
        "SKIMAGE": "10.7717/peerj.453", "DONUT": "10.1007/978-3-031-19815-1_29",
        "DETR": "10.1007/978-3-030-58452-8_13", "DATASHEETS": "10.1145/3458723",
        "PECH": "10.1109/icpr.2000.903548", "CIEDE2000": "10.1002/col.20070"}
ARXIV = {"CLIP": "2103.00020", "IMAGENETC": "1903.12261", "PPOCR": "2009.09941",
         "SAM2": "2408.00714", "DINOV2": "2304.07193", "NORTHCUTT": "2103.14749",
         "PYTORCH": "1912.01703", "QARI": "2506.02295", "TROJAN": "2111.00169"}
UA = {"User-Agent": "aiimagekit-research-citation-check/1.0"}

def get(url: str) -> bytes:
    for a in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:  # noqa: S310
                return r.read()
        except Exception:
            time.sleep(3 + 3 * a)
    return b""

rows = []
for k, doi in DOIS.items():
    raw = get("https://api.crossref.org/works/" + doi)
    if not raw:
        rows.append({"key": k, "id": doi, "status": "NETWORK_ERROR"}); continue
    m = json.loads(raw)["message"]
    a = m.get("author", [{}])
    rows.append({"key": k, "id": doi, "status": "DOI_RESOLVES", "title": (m.get("title") or [""])[0],
                 "first_author": (a[0].get("given", "") + " " + a[0].get("family", "")).strip() if a else "",
                 "venue": (m.get("container-title") or [""])[0],
                 "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0]})
    time.sleep(1)
for k, aid in ARXIV.items():
    raw = get("https://export.arxiv.org/api/query?id_list=" + aid).decode("utf-8", "replace")
    t = re.findall(r"<title>(.*?)</title>", raw, re.S)
    au = re.findall(r"<name>(.*?)</name>", raw)
    pub = re.findall(r"<published>(\d{4})", raw)
    jr = re.findall(r"<arxiv:journal_ref[^>]*>(.*?)</arxiv:journal_ref>", raw, re.S)
    ok = len(t) > 1
    rows.append({"key": k, "id": "arXiv:" + aid, "status": "ARXIV_FOUND" if ok else "NOT_FOUND",
                 "title": " ".join(t[1].split()) if ok else "", "first_author": au[0] if au else "",
                 "year": pub[0] if pub else None, "journal_ref": jr[0].strip() if jr else None})
    time.sleep(3)
json.dump({"accessed": time.strftime("%Y-%m-%d"), "rows": rows}, open(sys.argv[1], "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
for r in rows:
    print(r["key"], "|", r["status"], "|", r.get("first_author"), "|", r.get("venue", r.get("journal_ref")), r.get("year"), "|", r.get("title", "")[:70])
