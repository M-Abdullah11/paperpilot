"""Shared pieces for both systems, and Step 3: the plain RAG baseline.

Both systems collect *evidence items*, number them [1], [2], ... and ask the
model to cite those numbers. Each number maps back to exactly one (paper, page),
so a citation in the answer can be checked against the gold source pages.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .index import Hit, Retriever
from .llm import LLM, Usage

NOT_FOUND = "I could not find this in the indexed papers."

# Accepts [2], [1, 4], [1-3], [1][2] and full-width 【2】 (some open models use these).
_CITE = re.compile(r"[\[【]\s*(\d+(?:\s*[,;–-]\s*\d+)*)\s*[\]】]")


@dataclass
class Evidence:
    n: int
    paper_id: str
    paper_name: str
    page: int
    text: str
    kind: str = "chunk"  # "chunk" (from search) or "page" (from read_page)

    def render(self, max_chars: int | None = None) -> str:
        body = self.text if max_chars is None else self.text[:max_chars]
        return f"[{self.n}] ({self.paper_name}, arXiv:{self.paper_id}, page {self.page})\n{body}"


@dataclass
class Answer:
    question: str
    text: str
    evidence: list[Evidence]
    system: str
    trace: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0

    def cited_numbers(self) -> list[int]:
        return parse_citations(self.text)

    def citations(self) -> list[Evidence]:
        by_n = {e.n: e for e in self.evidence}
        return [by_n[n] for n in self.cited_numbers() if n in by_n]

    def cited_pages(self) -> list[tuple[str, int]]:
        seen, out = set(), []
        for e in self.citations():
            key = (e.paper_id, e.page)
            if key not in seen:
                seen.add(key)
                out.append(key)
        return out

    def abstained(self) -> bool:
        return "could not find" in self.text.lower()


def parse_citations(text: str) -> list[int]:
    """'... as shown [2], and [3, 5].' -> [2, 3, 5] (order kept, duplicates removed)."""
    out: list[int] = []
    for group in _CITE.findall(text):
        for part in re.split(r"\s*[,;]\s*", group.strip()):
            m = re.fullmatch(r"(\d+)\s*[–-]\s*(\d+)", part)
            nums = range(int(m.group(1)), int(m.group(2)) + 1) if m and int(m.group(2)) - int(m.group(1)) < 20 else [int(re.match(r"\d+", part).group())]
            for n in nums:
                if n not in out:
                    out.append(n)
    return out


def split_sentences(text: str) -> list[str]:
    """Split an answer into claims. Simple rule: end punctuation followed by a capital or a quote."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def hits_to_evidence(hits: list[Hit], start: int = 1) -> list[Evidence]:
    return [
        Evidence(start + i, h.chunk.paper_id, h.chunk.paper_name, h.chunk.page, h.chunk.text)
        for i, h in enumerate(hits)
    ]


ANSWER_RULES = f"""Rules:
- Use ONLY the numbered passages. Do not use outside knowledge.
- After every sentence that states a fact, cite the passage(s) that support it, like [2] or [1, 4].
- Be concise: 1-4 sentences. Give exact numbers and names when the passages have them.
- If the passages do not contain the answer, reply exactly: "{NOT_FOUND}\""""


def baseline_answer(question: str, retriever: Retriever, llm: LLM, top_k: int = 6) -> Answer:
    """Plain RAG: one retrieval with the raw question, one LLM call."""
    t0 = time.time()
    before = Usage(**vars(llm.usage))
    evidence = hits_to_evidence(retriever.search(question, k=top_k))
    passages = "\n\n".join(e.render() for e in evidence)
    messages = [
        {"role": "system", "content": "You answer questions about scientific papers.\n" + ANSWER_RULES},
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}\nAnswer:"},
    ]
    text = llm.chat(messages).strip()
    return Answer(
        question=question,
        text=text,
        evidence=evidence,
        system="baseline",
        trace=[{"step": "search", "query": question, "found": [e.n for e in evidence]}],
        usage=_diff(llm.usage, before),
        latency_s=time.time() - t0,
    )


def _diff(after: Usage, before: Usage) -> Usage:
    return Usage(**{k: getattr(after, k) - getattr(before, k) for k in vars(after)})
