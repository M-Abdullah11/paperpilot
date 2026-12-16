"""Embed data/chunks.jsonl and write the FAISS index."""
import argparse
import time

import _path  # noqa: F401
from paperpilot.config import load_config
from paperpilot.index import SentenceTransformerEmbedder, build_index
from paperpilot.ingest import load_chunks

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)

chunks = load_chunks(cfg["paths"]["chunks"])
emb = SentenceTransformerEmbedder(cfg["embedding"]["model"], cfg["embedding"]["query_prefix"], cfg["embedding"]["batch_size"])
t0 = time.time()
build_index(chunks, emb, cfg["paths"]["index_dir"])
print(f"Indexed {len(chunks)} chunks with {cfg['embedding']['model']} in {time.time() - t0:.1f}s")
