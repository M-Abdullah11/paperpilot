"""Step 5 (scoring): answer accuracy and citation correctness.

Answer accuracy is graded by an LLM judge against the hand-checked gold answer
(correct = 1, partial = 0.5, incorrect = 0). LLM judges can be wrong, so
scripts/judge_agreement.py measures how often the judge agrees with a human on
a sample; report that number next to the results.

Citation metrics compare the (paper, page) pairs the answer cites with the gold
source pages:
  citation_precision = cited pages that are gold / all cited pages
  citation_hit       = 1 if at least one cited page is gold
  retrieval_recall   = 1 if any gold page was in the evidence the system saw at all
The last one separates "never found it" from "found it but cited badly".
"""
from __future__ import annotations

import random
import re
from collections import Counter

from .llm import LLM

UNANSWERABLE = "NOT_IN_CORPUS"

JUDGE_SYSTEM = """You grade answers to questions about scientific papers.
Compare the candidate answer with the reference answer.
- "correct": contains the key facts of the reference (numbers must match) and nothing that contradicts it.
- "partial": some key facts right, but incomplete or with a minor error.
- "incorrect": wrong, contradicts the reference, or does not answer.
Ignore citation markers like [2] and differences in wording.
Reply with JSON: {"label": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}"""

LABEL_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge_answer(judge: LLM, question: str, reference: str, candidate: str) -> tuple[str, str]:
    out = judge.chat_json(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"Question: {question}\nReference answer: {reference}\nCandidate answer: {candidate}"},
        ]
    )
    label = str(out.get("label", "incorrect")).lower().strip()
    return (label if label in LABEL_SCORE else "incorrect"), str(out.get("reason", ""))


def score_unanswerable(abstained: bool) -> tuple[str, str]:
    return ("correct", "abstained") if abstained else ("incorrect", "answered an unanswerable question")


def citation_scores(cited: list[tuple[str, int]], gold: list[tuple[str, int]], seen: list[tuple[str, int]]) -> dict:
    gold_set, seen_set = set(gold), set(seen)
    hits = [c for c in cited if c in gold_set]
    return {
        "n_citations": len(cited),
        "citation_precision": (len(hits) / len(cited)) if cited else 0.0,
        "citation_hit": 1.0 if hits else 0.0,
        "retrieval_recall": 1.0 if gold_set & seen_set else 0.0,
    }


def token_f1(pred: str, ref: str) -> float:
    """SQuAD-style token overlap, a cheap judge-free sanity metric."""
    norm = lambda s: re.sub(r"\[\d+(?:,\s*\d+)*\]|[^a-z0-9. ]", " ", s.lower()).split()
    p, r = norm(pred), norm(ref)
    common = sum((Counter(p) & Counter(r)).values())
    if not p or not r or common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """95% confidence interval of the mean. With ~50 questions, intervals are wide; say so."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n_boot))
    return means[int(n_boot * alpha / 2)], means[int(n_boot * (1 - alpha / 2)) - 1]


def paired_bootstrap_pvalue(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 0) -> float:
    """One-sided p-value that system b is not better than a on the same questions."""
    assert len(a) == len(b)
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    observed = sum(diffs) / len(diffs)
    centered = [d - observed for d in diffs]
    count = sum(1 for _ in range(n_boot) if sum(rng.choices(centered, k=len(centered))) / len(centered) >= observed)
    return (count + 1) / (n_boot + 1)
