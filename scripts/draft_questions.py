"""Draft candidate evaluation questions for YOU to check by hand.

    python scripts/draft_questions.py --n-single 50 --n-compare 8

Writes eval/questions_draft.jsonl. For each draft:
  1. Open the PDF at the given page and confirm the answer is really there.
  2. Rewrite the question in your own words (so it does not copy the passage's wording,
     which would make retrieval artificially easy).
  3. Fix the answer and the source page(s) if needed, set "verified": true,
     and copy it into eval/questions.jsonl.
Also write ~5 questions whose answer is NOT in any paper, with answer "NOT_IN_CORPUS",
to test whether the systems refuse instead of making things up.
"""
import argparse
import json
import random
import re
from pathlib import Path
from collections import defaultdict

import _path  # noqa: F401
from paperpilot.config import load_config
from paperpilot.ingest import load_chunks
from paperpilot.llm import LLM

SINGLE = """Write ONE exam question about this passage from the paper "{title}" ({name}).
The question must be answerable from this passage alone, ask about something specific
(a number, a design choice, a dataset, a result, a definition), and make sense without
seeing the passage (name the paper or method in the question).
Reply with JSON: {{"question": "...", "answer": "<short exact answer>", "type": "numeric|factual|method"}}
If the passage is references, an author list, or too vague, reply {{"skip": true}}.

Passage (page {page}):
{text}"""

COMPARE = """Write ONE question that compares the two papers below and needs BOTH passages to answer.
Reply with JSON: {{"question": "...", "answer": "<short answer using both>", "type": "comparison"}}
If the passages are not comparable, reply {{"skip": true}}.

Passage A: "{t1}" ({n1}), page {p1}:
{x1}

Passage B: "{t2}" ({n2}), page {p2}:
{x2}"""


def looks_like_references(text: str) -> bool:
    return len(re.findall(r"\[\d+\]|\b(19|20)\d\d\.|arXiv preprint|In Proceedings|Conference on", text)) > 6


ap = argparse.ArgumentParser()
ap.add_argument("--n-single", type=int, default=50)
ap.add_argument("--n-compare", type=int, default=8)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--out", default=None, help="output file (default eval/questions_draft.jsonl, overwritten)")
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)
rng = random.Random(args.seed)

chunks = [c for c in load_chunks(cfg["paths"]["chunks"]) if not looks_like_references(c.text) and c.page > 1]
by_paper = defaultdict(list)
for c in chunks:
    by_paper[c.paper_id].append(c)
papers = sorted(by_paper)

# round-robin over papers so every paper gets questions
picked = []
while len(picked) < args.n_single:
    for pid in papers:
        if len(picked) < args.n_single:
            picked.append(rng.choice(by_paper[pid]))

llm = LLM.from_config(cfg)
drafts = []
for c in picked:
    out = llm.chat_json([{"role": "user", "content": SINGLE.format(title=c.title, name=c.paper_name, page=c.page, text=c.text)}])
    if out.get("skip") or "question" not in out:
        continue
    drafts.append({**out, "sources": [{"paper_id": c.paper_id, "page": c.page}], "paper": c.paper_name, "passage": c.text})

for _ in range(args.n_compare):
    a, b = rng.sample(papers, 2)
    c1, c2 = rng.choice(by_paper[a]), rng.choice(by_paper[b])
    out = llm.chat_json([{"role": "user", "content": COMPARE.format(
        t1=c1.title, n1=c1.paper_name, p1=c1.page, x1=c1.text, t2=c2.title, n2=c2.paper_name, p2=c2.page, x2=c2.text)}])
    if out.get("skip") or "question" not in out:
        continue
    drafts.append({**out, "sources": [{"paper_id": c1.paper_id, "page": c1.page}, {"paper_id": c2.paper_id, "page": c2.page}],
                   "paper": f"{c1.paper_name} vs {c2.paper_name}", "passage": c1.text + "\n---\n" + c2.text})

path = args.out or cfg["paths"]["questions"].replace("questions.jsonl", "questions_draft.jsonl")
with open(path, "w", encoding="utf-8") as f:
    for i, d in enumerate(drafts, start=1):
        d = {"id": f"{Path(path).stem}_{i:03d}", "verified": False, **d}
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(f"Wrote {len(drafts)} drafts to {path}. Check each by hand before using it.")
