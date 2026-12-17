"""Build the document corpus and chunk it into passages.

    python -m rag.corpus --fetch   # download any missing Wikipedia articles, then chunk
    python -m rag.corpus           # chunk only (data/docs/*.txt -> data/passages.jsonl)

The first 16 articles are the frozen corpus from my RAGNova project (already in
data/docs/). The 6 added for this lab are downloaded once with --fetch and then
committed, so every run uses the same text even if Wikipedia changes later.

Passage ids are "<doc_slug>::<4-digit index>". Gold labels in data/eval_set.jsonl
are evidence quotes, not ids, so re-chunking does not break them
(see eval/eval_set.py).

Article text is from Wikipedia, licensed CC BY-SA 4.0 (see data/sources.json).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "docs"
SOURCES_PATH = ROOT / "data" / "sources.json"
PASSAGES_PATH = ROOT / "data" / "passages.jsonl"

CHUNK_SIZE = 400  # characters, same as RAGNova
CHUNK_OVERLAP = 50

# slug -> Wikipedia title. First 16 come from RAGNova; last 6 are new for this lab.
ARTICLES = {
    "gdpr": "General Data Protection Regulation",
    "ccpa": "California Consumer Privacy Act",
    "hipaa": "Health Insurance Portability and Accountability Act",
    "ferpa": "Family Educational Rights and Privacy Act",
    "coppa": "Children's Online Privacy Protection Act",
    "sox": "Sarbanes–Oxley Act",
    "pci_dss": "Payment Card Industry Data Security Standard",
    "iso27001": "ISO/IEC 27001",
    "nist_csf": "NIST Cybersecurity Framework",
    "eprivacy": "ePrivacy Directive",
    "dsa": "Digital Services Act",
    "ai_act": "Artificial Intelligence Act",
    "dpa2018": "Data Protection Act 2018",
    "pipeda": "Personal Information Protection and Electronic Documents Act",
    "lgpd": "General Personal Data Protection Law",
    "dodd_frank": "Dodd–Frank Wall Street Reform and Consumer Protection Act",
    # --- added for the lab ---
    "dpdp": "Digital Personal Data Protection Act, 2023",
    "pipl": "Personal Information Protection Law of the People's Republic of China",
    "glba": "Gramm–Leach–Bliley Act",
    "dma": "Digital Markets Act",
    "cra": "Cyber Resilience Act",
    "cpra": "California Privacy Rights Act",
}

DROP_SECTIONS = {
    "see also", "references", "external links", "further reading",
    "notes", "sources", "bibliography", "citations", "footnotes",
}
USER_AGENT = "rag-quality-lab/1.0 (student evaluation project; corpus builder)"


def fetch_missing() -> None:
    """Download articles that are not in data/docs/ yet. Existing files are never touched."""
    import requests

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    sources = {s["slug"]: s for s in json.loads(SOURCES_PATH.read_text())} if SOURCES_PATH.exists() else {}
    for slug, title in ARTICLES.items():
        if (DOCS_DIR / f"{slug}.txt").exists():
            continue
        resp = None
        for attempt in range(6):
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query", "format": "json", "formatversion": 2,
                    "prop": "extracts|revisions", "explaintext": 1, "exsectionformat": "wiki",
                    "rvprop": "ids|timestamp", "redirects": 1, "titles": title,
                },
                headers={"User-Agent": USER_AGENT},
                timeout=30,
            )
            if resp.status_code != 429:
                break
            time.sleep(5 * 2**attempt)
        resp.raise_for_status()
        time.sleep(2)  # be polite to the API
        page = resp.json()["query"]["pages"][0]
        if page.get("missing") or not page.get("extract"):
            print(f"!! {slug}: no article found for title {title!r}; fix the title in ARTICLES")
            continue
        text = clean(page["extract"])
        rev = page["revisions"][0]
        (DOCS_DIR / f"{slug}.txt").write_text(text, encoding="utf-8")
        sources[slug] = {
            "slug": slug,
            "title": page["title"],
            "revision_id": rev["revid"],
            "revision_timestamp": rev["timestamp"],
            "url": f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
            "license": "CC BY-SA 4.0",
            "chars": len(text),
        }
        print(f"fetched {slug:<10} rev={rev['revid']} chars={len(text)}")
    ordered = [sources[s] for s in ARTICLES if s in sources]
    SOURCES_PATH.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n")


def clean(text: str) -> str:
    """Drop reference/link sections and keep section headings as plain lines."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines():
        heading = re.fullmatch(r"\s*(=+)\s*(.*?)\s*=+\s*", line)
        if heading:
            level, name = len(heading.group(1)), heading.group(2).strip().lower()
            if level == 2:
                skipping = name in DROP_SECTIONS
            if not skipping:
                out.append(heading.group(2).strip())
            continue
        if not skipping:
            out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def chunk() -> list[dict]:
    """Split every available document into ~400-character overlapping passages."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    titles = {s["slug"]: s["title"] for s in json.loads(SOURCES_PATH.read_text())}
    passages = []
    for slug in ARTICLES:
        path = DOCS_DIR / f"{slug}.txt"
        if not path.exists():
            print(f"!! {slug}: data/docs/{slug}.txt missing (run with --fetch)")
            continue
        for idx, piece in enumerate(splitter.split_text(path.read_text(encoding="utf-8"))):
            passages.append({"id": f"{slug}::{idx:04d}", "doc": slug,
                             "title": titles.get(slug, slug), "text": piece})
    with PASSAGES_PATH.open("w", encoding="utf-8") as fh:
        for p in passages:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    n_docs = len({p["doc"] for p in passages})
    print(f"wrote {len(passages)} passages from {n_docs} documents -> data/passages.jsonl")
    if n_docs < 20:
        print(f"!! only {n_docs} documents; the lab needs 20+. Run: python -m rag.corpus --fetch")
    return passages


def load_passages() -> list[dict]:
    with PASSAGES_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build data/passages.jsonl")
    parser.add_argument("--fetch", action="store_true", help="download missing articles first")
    args = parser.parse_args()
    if args.fetch:
        fetch_missing()
    chunk()
