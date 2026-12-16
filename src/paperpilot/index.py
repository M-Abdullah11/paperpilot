"""Step 2: embed chunks and store them in a FAISS index; search it at query time.

Embeddings are L2-normalised, so inner product == cosine similarity and we can
use an exact IndexFlatIP. With a few thousand chunks, exact search takes
milliseconds, so an approximate index (IVF/HNSW) would add error for no gain.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .ingest import Chunk, load_chunks


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, query_prefix: str = "", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=True
        ).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True).astype("float32")


@dataclass
class Hit:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {**asdict(self.chunk), "score": round(self.score, 4)}


def build_index(chunks: list[Chunk], embedder: Embedder, index_dir: str) -> None:
    import faiss

    vecs = embedder.embed_passages([c.text for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(Path(index_dir) / "chunks.faiss"))
    with open(Path(index_dir) / "chunk_ids.json", "w") as f:
        json.dump([c.chunk_id for c in chunks], f)


class Retriever:
    """Vector search plus whole-page lookup (the agent's read_page tool needs pages, not chunks)."""

    def __init__(self, chunks: list[Chunk], index, embedder: Embedder):
        self.chunks = chunks
        self.index = index
        self.embedder = embedder
        self._pages: dict[tuple[str, int], list[Chunk]] = defaultdict(list)
        for c in chunks:
            self._pages[(c.paper_id, c.page)].append(c)
        self.papers = {c.paper_id: (c.paper_name, c.title) for c in chunks}

    @classmethod
    def load(cls, chunks_path: str, index_dir: str, embedder: Embedder) -> "Retriever":
        import faiss

        chunks = load_chunks(chunks_path)
        index = faiss.read_index(str(Path(index_dir) / "chunks.faiss"))
        with open(Path(index_dir) / "chunk_ids.json") as f:
            ids = json.load(f)
        if ids != [c.chunk_id for c in chunks]:
            raise RuntimeError("Index and chunks.jsonl are out of sync. Re-run scripts/build_index.py.")
        return cls(chunks, index, embedder)

    def search(self, query: str, k: int = 6, paper_id: str | None = None) -> list[Hit]:
        q = self.embedder.embed_query(query)
        # over-fetch when filtering by paper, then keep the first k that match
        n = min(len(self.chunks), k * 10 if paper_id else k)
        scores, idx = self.index.search(q, n)
        hits = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            if paper_id and c.paper_id != paper_id:
                continue
            hits.append(Hit(c, float(s)))
            if len(hits) == k:
                break
        return hits

    def resolve_paper(self, ref: str) -> str | None:
        """Accept an arXiv ID or a short name like 'blip-2'."""
        if ref in self.papers:
            return ref
        for pid, (name, _) in self.papers.items():
            if name.lower() == ref.lower():
                return pid
        return None

    def get_page(self, paper_id: str, page: int, max_chars: int = 6000) -> str | None:
        """Reassemble a page from its chunks, removing the overlap between consecutive chunks."""
        parts = self._pages.get((paper_id, page))
        if not parts:
            return None
        parts = sorted(parts, key=lambda c: int(c.chunk_id.rsplit("_c", 1)[1]))
        words = parts[0].text.split()
        for prev, cur in zip(parts, parts[1:]):
            prev_w, cur_w = prev.text.split(), cur.text.split()
            overlap = 0
            for n in range(min(len(prev_w), len(cur_w)), 0, -1):
                if prev_w[-n:] == cur_w[:n]:
                    overlap = n
                    break
            words += cur_w[overlap:]
        return " ".join(words)[:max_chars]
