"""How much can we trust the LLM judge? Compare it with your own grades.

1. python scripts/judge_agreement.py --export 25     -> results/judge_sample.csv
2. Fill the empty "human_label" column (correct / partial / incorrect) yourself,
   WITHOUT looking at judge_label first if you can (hide that column).
3. python scripts/judge_agreement.py                 -> agreement + Cohen's kappa
"""
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from paperpilot.config import load_config
from paperpilot.metrics import UNANSWERABLE

ap = argparse.ArgumentParser()
ap.add_argument("--export", type=int, default=0, help="sample this many answers for manual grading")
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)
out = Path(cfg["paths"]["results_dir"])
sample_path = out / "judge_sample.csv"

if args.export:
    df = pd.read_csv(out / "per_question.csv")
    df = df[df["gold_answer"] != UNANSWERABLE].sample(n=args.export, random_state=0)
    df = df[["system", "qid", "question", "gold_answer", "answer", "judge_label"]].assign(human_label="")
    df.to_csv(sample_path, index=False)
    print(f"Wrote {sample_path}. Fill in human_label, then run this script without --export.")
    raise SystemExit

df = pd.read_csv(sample_path).dropna(subset=["human_label"])
df["human_label"] = df["human_label"].str.strip().str.lower()
n = len(df)
agree = (df["human_label"] == df["judge_label"]).mean()
# Cohen's kappa: agreement corrected for chance
ph, pj = Counter(df["human_label"]), Counter(df["judge_label"])
pe = sum((ph[k] / n) * (pj[k] / n) for k in set(ph) | set(pj))
kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
print(f"n={n}  raw agreement={agree:.2f}  Cohen's kappa={kappa:.2f}")
print(pd.crosstab(df["human_label"], df["judge_label"], rownames=["human"], colnames=["judge"]))
