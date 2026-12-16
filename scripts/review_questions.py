"""Go through the drafts one by one and save the ones you approve to eval/questions.jsonl.

    python scripts/review_questions.py            # review drafts
    python scripts/review_questions.py --add      # type in your own question (e.g. an unanswerable one)

For each draft you see the question, the proposed answer, the source passage and a link that
opens the PDF at the right page. Check the answer in the PDF, then:
    k = keep (you can reword the question and fix the answer/pages first)
    s = skip (drop this draft)
    q = quit (progress is saved; run again later to continue)
"""
import argparse
import json
import textwrap
from pathlib import Path

import _path  # noqa: F401
from paperpilot.config import load_config


def ask(prompt: str, default: str = "") -> str:
    shown = f" [{default}]" if default else ""
    val = input(f"{prompt}{shown}: ").strip()
    return val or default


def parse_sources(text: str) -> list[dict]:
    """'2301.12597:4, 2304.08485:5' -> [{"paper_id": "2301.12597", "page": 4}, ...]"""
    out = []
    for part in text.replace(";", ",").split(","):
        if ":" in part:
            pid, page = part.strip().rsplit(":", 1)
            out.append({"paper_id": pid.strip(), "page": int(page)})
    return out


def fmt_sources(sources: list[dict]) -> str:
    return ", ".join(f"{s['paper_id']}:{s['page']}" for s in sources)


ap = argparse.ArgumentParser()
ap.add_argument("--add", action="store_true", help="write a question by hand")
ap.add_argument("--drafts", default=None, help="drafts file (default eval/questions_draft.jsonl)")
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)
qpath = Path(cfg["paths"]["questions"])
dpath = Path(args.drafts) if args.drafts else qpath.with_name("questions_draft.jsonl")
logpath = qpath.with_name(".reviewed_drafts")

existing = [json.loads(l) for l in qpath.read_text(encoding="utf-8").splitlines() if l.strip()] if qpath.exists() else []
reviewed = set(logpath.read_text().split()) if logpath.exists() else set()


def save(q: dict) -> None:
    q["id"] = f"q{len(existing) + 1:03d}"
    existing.append(q)
    with open(qpath, "a", encoding="utf-8") as f:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"  saved as {q['id']} ({len(existing)} questions in {qpath.name})")


if args.add:
    print("Write your own question. For a question whose answer is NOT in any paper, answer NOT_IN_CORPUS.")
    while True:
        question = ask("\nQuestion (empty to stop)")
        if not question:
            break
        answer = ask("Answer")
        if answer == "NOT_IN_CORPUS":
            save({"question": question, "answer": answer, "sources": [], "type": "unanswerable", "verified": True})
            continue
        sources = parse_sources(ask("Source pages as arxiv_id:page, comma separated"))
        qtype = ask("Type (numeric/factual/method/comparison)", "factual")
        save({"question": question, "answer": answer, "sources": sources, "type": qtype, "verified": True})
    raise SystemExit

drafts = [json.loads(l) for l in dpath.read_text(encoding="utf-8").splitlines() if l.strip()]
todo = [d for d in drafts if d["id"] not in reviewed]
print(f"{len(todo)} of {len(drafts)} drafts left to review. {len(existing)} questions saved so far.")

for i, d in enumerate(todo, start=1):
    print("\n" + "=" * 80)
    print(f"Draft {d['id']} ({i}/{len(todo)}), {d.get('paper', '')}, type: {d.get('type', '')}")
    for s in d["sources"]:
        print(f"  open: https://arxiv.org/pdf/{s['paper_id']}#page={s['page']}   (or data/pdfs/{s['paper_id']}.pdf, page {s['page']})")
    print("\nPassage:\n" + textwrap.fill(d.get("passage", ""), 100, initial_indent="  ", subsequent_indent="  "))
    print(f"\nQ: {d['question']}\nA: {d['answer']}")
    choice = ask("\nk = keep, s = skip, q = quit", "k").lower()
    if choice == "q":
        break
    if choice == "k":
        print("Press Enter to keep a value, or type a new one. Reword the question in your own words.")
        question = ask("Question", d["question"])
        answer = ask("Answer", d["answer"])
        sources = parse_sources(ask("Source pages (arxiv_id:page, ...)", fmt_sources(d["sources"])))
        qtype = ask("Type (numeric/factual/method/comparison)", d.get("type", "factual"))
        save({"question": question, "answer": answer, "sources": sources, "type": qtype,
              "verified": True, "from_draft": d["id"]})
    with open(logpath, "a") as f:
        f.write(d["id"] + "\n")

print(f"\nDone for now: {len(existing)} questions in {qpath}.")
