"""Wire config -> retriever + LLM -> a system you can ask questions."""
from __future__ import annotations

from .agent import PaperAgent
from .index import Retriever, SentenceTransformerEmbedder
from .llm import LLM
from .rag import Answer, baseline_answer

SYSTEMS = ("baseline", "agent_noverify", "agent")


def load_retriever(cfg: dict) -> Retriever:
    emb = SentenceTransformerEmbedder(
        cfg["embedding"]["model"], cfg["embedding"]["query_prefix"], cfg["embedding"]["batch_size"]
    )
    return Retriever.load(cfg["paths"]["chunks"], cfg["paths"]["index_dir"], emb)


def make_system(name: str, retriever: Retriever, llm: LLM, cfg: dict):
    """Return a function question -> Answer."""
    if name == "baseline":
        return lambda q: baseline_answer(q, retriever, llm, cfg["retrieval"]["top_k"])
    if name == "agent":
        return PaperAgent(retriever, llm, cfg, verify=True).answer
    if name == "agent_noverify":  # ablation: same agent without the self-check
        return PaperAgent(retriever, llm, cfg, verify=False).answer
    raise ValueError(f"Unknown system {name}; choose from {SYSTEMS}")


def ask(question: str, system: str, cfg: dict, retriever: Retriever | None = None, llm: LLM | None = None) -> Answer:
    retriever = retriever or load_retriever(cfg)
    llm = llm or LLM.from_config(cfg)
    return make_system(system, retriever, llm, cfg)(question)
