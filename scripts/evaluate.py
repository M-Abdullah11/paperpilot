"""Run systems on eval/questions.jsonl and write results/per_question.csv + results/summary.csv.

    python scripts/evaluate.py                       # all systems, verified questions only
    python scripts/evaluate.py --systems baseline agent --limit 5   # quick check

The run is resumable: rows already in per_question.csv are skipped, so a rate-limit
error halfway through costs nothing. Delete the CSV to start over.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from paperpilot.config import load_config
from paperpilot.llm import LLM, LLMError
from paperpilot.metrics import (
    LABEL_SCORE,
    UNANSWERABLE,
    bootstrap_ci,
    citation_scores,
    judge_answer,
    paired_bootstrap_pvalue,
    score_unanswerable,
    token_f1,
)
from paperpilot.pipeline import SYSTEMS, load_retriever, make_system

ap = argparse.ArgumentParser()
ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=SYSTEMS)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--include-unverified", action="store_true")
ap.add_argument("--summary-only", action="store_true",
                help="don't run anything; summarise only the questions that all systems have finished")
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)
out_dir = Path(cfg["paths"]["results_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
pq_path, trace_path = out_dir / "per_question.csv", out_dir / "traces.jsonl"

questions = [json.loads(l) for l in open(cfg["paths"]["questions"], encoding="utf-8") if l.strip()]
all_text = {q["id"]: q["question"] for q in questions}
if not args.include_unverified:
    unverified = [q["id"] for q in questions if not q.get("verified")]
    if unverified:
        print(f"Skipping {len(unverified)} unverified question(s). Check them by hand and set verified=true.")
    questions = [q for q in questions if q.get("verified")]
questions = questions[: args.limit]
print(f"{len(questions)} questions x {len(args.systems)} systems")

done = set()
rows = []
if pq_path.exists():
    prev = pd.read_csv(pq_path)
    # keyed on the question text too, so editing a question re-runs it instead of reusing a stale row
    prev = prev[[all_text.get(qid) == text for qid, text in zip(prev["qid"], prev["question"])]]
    rows = prev.to_dict("records")
    done = set(zip(prev["system"], prev["qid"]))

if args.summary_only:
    finished = [q for q in questions if all((s, q["id"]) in done for s in args.systems)]
    print(f"Summary only: {len(finished)} of {len(questions)} questions are finished for every system.")
    questions = finished
else:
    retriever = load_retriever(cfg)
    llm = LLM.from_config(cfg, "llm")
    judge = LLM.from_config(cfg, "judge")
    systems = {s: make_system(s, retriever, llm, cfg) for s in args.systems}

    for q in questions:
        gold = [(s["paper_id"], int(s["page"])) for s in q.get("sources", [])]
        unanswerable = q["answer"] == UNANSWERABLE
        for name, run in systems.items():
            if (name, q["id"]) in done:
                continue
            try:
                a = run(q["question"])
                err = next((t["error"] for t in a.trace if t.get("step") == "error"), None)
            except LLMError as e:
                err = str(e)
            if err:  # don't save a failed run as a wrong answer; stop so a rerun can resume here
                print(f"\n[{name}] {q['id']}: LLM error, stopping. Fix it (or wait for the rate limit) and rerun.\n{err}")
                raise SystemExit(1)
            if unanswerable:
                label, reason = score_unanswerable(a.abstained())
            else:
                label, reason = judge_answer(judge, q["question"], q["answer"], a.text)
            seen = list({(e.paper_id, e.page) for e in a.evidence})
            cs = citation_scores(a.cited_pages(), gold, seen) if not unanswerable else {}
            row = {
                "system": name,
                "qid": q["id"],
                "qtype": q.get("type", ""),
                "question": q["question"],
                "gold_answer": q["answer"],
                "answer": a.text,
                "judge_label": label,
                "judge_reason": reason,
                "accuracy": LABEL_SCORE[label],
                "token_f1": token_f1(a.text, q["answer"]) if not unanswerable else None,
                "abstained": a.abstained(),
                "gold_pages": ";".join(f"{p}:{n}" for p, n in gold),
                "cited_pages": ";".join(f"{p}:{n}" for p, n in a.cited_pages()),
                **cs,
                "llm_calls": a.usage.calls,
                "prompt_tokens": a.usage.prompt_tokens,
                "completion_tokens": a.usage.completion_tokens,
                "steps": len(a.trace),
                # LLM time for this answer, excluding rate-limit waits (counted the same for cached calls)
                "latency_s": round(a.usage.seconds, 2),
                "wall_s": round(a.latency_s, 2),
                "cached": a.usage.cached_calls == a.usage.calls,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(pq_path, index=False)  # save after every answer
            with open(trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"system": name, "qid": q["id"], "answer": a.text, "trace": a.trace}) + "\n")
            print(f"[{name:15s}] {q['id']}: {label:9s} cites={row['cited_pages'] or '-'}")

# ---- summary ---------------------------------------------------------------
df = pd.DataFrame(rows)
df = df[df["qid"].isin({q["id"] for q in questions})]
summary = []
for name in args.systems:
    d = df[df["system"] == name]
    ans = d[d["gold_answer"] != UNANSWERABLE]
    una = d[d["gold_answer"] == UNANSWERABLE]
    rec = {"system": name, "n_questions": len(d), "n_answerable": len(ans), "n_unanswerable": len(una)}
    for m in ["accuracy", "citation_precision", "citation_hit", "retrieval_recall"]:
        vals = ans[m].astype(float).tolist()
        lo, hi = bootstrap_ci(vals)
        rec[m] = round(sum(vals) / len(vals), 3) if vals else None
        rec[f"{m}_ci95"] = f"[{lo:.2f}, {hi:.2f}]"
    rec["token_f1"] = round(ans["token_f1"].astype(float).mean(), 3) if len(ans) else None
    rec["abstention_acc"] = round(una["accuracy"].mean(), 3) if len(una) else None
    rec["false_abstention_rate"] = round(ans["abstained"].mean(), 3) if len(ans) else None
    rec["mean_llm_calls"] = round(d["llm_calls"].mean(), 2)
    rec["mean_tokens"] = round((d["prompt_tokens"] + d["completion_tokens"]).mean(), 0)
    rec["median_latency_s"] = round(d["latency_s"].median(), 2) if len(d) else None
    summary.append(rec)

if "baseline" in args.systems:
    base = df[(df["system"] == "baseline") & (df["gold_answer"] != UNANSWERABLE)].set_index("qid")
    for rec in summary:
        if rec["system"] == "baseline":
            continue
        other = df[(df["system"] == rec["system"]) & (df["gold_answer"] != UNANSWERABLE)].set_index("qid")
        common = base.index.intersection(other.index)
        if len(common) < 10:  # a p-value on a handful of questions is meaningless
            continue
        for m in ["accuracy", "citation_precision"]:
            rec[f"p_{m}_vs_baseline"] = round(
                paired_bootstrap_pvalue(base.loc[common, m].astype(float).tolist(), other.loc[common, m].astype(float).tolist()), 4
            )

pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
print("\n" + pd.DataFrame(summary).to_string(index=False))
print(f"\nWrote {pq_path} and {out_dir / 'summary.csv'}. Next: python scripts/plot_results.py")
