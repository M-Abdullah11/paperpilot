"""Step 1: download arXiv PDFs, extract text page by page, and split into chunks.

Design choice: a chunk never crosses a page boundary. That costs a little context
at page edges, but it means every chunk maps to exactly one (paper, page), which
is what makes page-level citations exact and checkable.
"""
from __future__ import annotations

import csv
import difflib
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{id}"
ATOM = "{http://www.w3.org/2005/Atom}"
HEADERS = {"User-Agent": "paperpilot-research-bot/0.1"}


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str      # arXiv ID
    paper_name: str    # short name, e.g. "BLIP-2"
    title: str
    page: int          # 1-based page number, as printed by a PDF viewer
    text: str


def read_papers_list(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch_titles(arxiv_ids: list[str]) -> dict[str, str]:
    """Ask the arXiv API for the real titles, so a wrong ID in papers.csv is caught early."""
    r = requests.get(
        ARXIV_API,
        params={"id_list": ",".join(arxiv_ids), "max_results": len(arxiv_ids)},
        headers=HEADERS,
        timeout=60,
    )
    r.raise_for_status()
    titles = {}
    for entry in ET.fromstring(r.text).findall(f"{ATOM}entry"):
        abs_id = entry.findtext(f"{ATOM}id", "").rsplit("/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", abs_id)
        titles[base_id] = " ".join(entry.findtext(f"{ATOM}title", "").split())
    return titles


def title_similarity(a: str, b: str) -> float:
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def download_pdfs(papers: list[dict], pdf_dir: str, sleep_s: float = 3.0) -> list[dict]:
    """Download each PDF once (skips files that exist). arXiv asks for ~3 s between requests."""
    Path(pdf_dir).mkdir(parents=True, exist_ok=True)
    real_titles = fetch_titles([p["arxiv_id"] for p in papers])
    manifest = []
    for p in papers:
        pid = p["arxiv_id"]
        real = real_titles.get(pid, "")
        sim = title_similarity(real, p["expected_title"])
        if sim < 0.8:
            print(f"  WARNING {pid}: expected '{p['expected_title']}' but arXiv says '{real}' (sim={sim:.2f})")
        out = Path(pdf_dir) / f"{pid}.pdf"
        if not out.exists():
            print(f"  downloading {pid} ({p['short_name']})")
            r = requests.get(ARXIV_PDF.format(id=pid), headers=HEADERS, timeout=120)
            r.raise_for_status()
            out.write_bytes(r.content)
            time.sleep(sleep_s)
        manifest.append({**p, "title": real or p["expected_title"], "title_match": round(sim, 2), "pdf": str(out)})
    return manifest


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_WS = re.compile(r"\s+")


def clean_page_text(text: str) -> str:
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # re-join words split across lines: "trans-\nformer"
    return _WS.sub(" ", text).strip()


def extract_pages(pdf_path: str) -> list[str]:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return [clean_page_text(page.get_text("text")) for page in doc]


def chunk_page(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    """Sliding window over words. Overlap keeps a sentence that straddles a boundary intact once."""
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")
    words = text.split()
    if not words:
        return []
    step = chunk_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def build_chunks(manifest: list[dict], chunk_words: int, overlap_words: int, min_words: int = 25) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in manifest:
        for page_no, text in enumerate(extract_pages(p["pdf"]), start=1):
            for i, piece in enumerate(chunk_page(text, chunk_words, overlap_words)):
                if len(piece.split()) < min_words:  # skip near-empty pages (figures only, etc.)
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{p['arxiv_id']}_p{page_no}_c{i}",
                        paper_id=p["arxiv_id"],
                        paper_name=p["short_name"],
                        title=p["title"],
                        page=page_no,
                        text=piece,
                    )
                )
    return chunks


def save_chunks(chunks: list[Chunk], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: str) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def save_manifest(manifest: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
