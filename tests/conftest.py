import hashlib
import json

import numpy as np
import pytest

from paperpilot.index import Retriever
from paperpilot.ingest import Chunk
from paperpilot.llm import Usage


class HashEmbedder:
    """Bag-of-words hashing embedder: deterministic, no model download, good enough for tests."""

    dim = 256

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)[None, :]


class ScriptedLLM:
    """Returns pre-written replies in order; records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.usage = Usage()
        self.model = "scripted"

    def chat(self, messages, json_mode=False):
        self.sent.append(messages)
        self.usage.calls += 1
        r = self.replies.pop(0)
        return r if isinstance(r, str) else json.dumps(r)

    def chat_json(self, messages):
        return json.loads(self.chat(messages, json_mode=True))


CHUNKS = [
    Chunk("2301.12597_p3_c0", "2301.12597", "BLIP-2", "BLIP-2", 3, "The Q-Former uses 32 learnable query embeddings with dimension 768."),
    Chunk("2301.12597_p4_c0", "2301.12597", "BLIP-2", "BLIP-2", 4, "BLIP-2 is pre-trained on 129M images including COCO and LAION."),
    Chunk("2111.06377_p5_c0", "2111.06377", "MAE", "MAE", 5, "MAE masks a high ratio of 75 percent of image patches."),
    Chunk("2111.06377_p6_c0", "2111.06377", "MAE", "MAE", 6, "The decoder is lightweight with 8 blocks and width 512."),
]


@pytest.fixture
def retriever():
    import faiss

    emb = HashEmbedder()
    index = faiss.IndexFlatIP(emb.dim)
    index.add(emb.embed_passages([c.text for c in CHUNKS]))
    return Retriever(CHUNKS, index, emb)


@pytest.fixture
def cfg():
    return {
        "retrieval": {"top_k": 2},
        "agent": {"max_steps": 6, "max_revisions": 1, "read_page_chars": 2000},
    }
