"""Download the papers in data/papers.csv and write data/chunks.jsonl."""
import argparse

import _path  # noqa: F401
from paperpilot.config import load_config
from paperpilot.ingest import build_chunks, download_pdfs, read_papers_list, save_chunks, save_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)
P = cfg["paths"]

papers = read_papers_list(P["papers_list"])
print(f"{len(papers)} papers in {P['papers_list']}")
manifest = download_pdfs(papers, P["pdf_dir"])
save_manifest(manifest, P["papers_list"].replace("papers.csv", "manifest.csv"))
bad = [m for m in manifest if m["title_match"] < 0.8]
if bad:
    print(f"\n{len(bad)} paper(s) have a title mismatch. Fix their IDs in papers.csv before indexing.")

chunks = build_chunks(manifest, cfg["chunking"]["chunk_words"], cfg["chunking"]["overlap_words"])
save_chunks(chunks, P["chunks"])
pages = len({(c.paper_id, c.page) for c in chunks})
print(f"\nWrote {len(chunks)} chunks from {pages} pages of {len(manifest)} papers -> {P['chunks']}")
