"""Turn results/per_question.csv into results/comparison.png and results/cost.png."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import _path  # noqa: F401
from paperpilot.config import load_config
from paperpilot.metrics import UNANSWERABLE, bootstrap_ci

COLORS = {"baseline": "#257de0", "agent_noverify": "#f47230", "agent": "#00b894"}  # fixed per system
LABELS = {"baseline": "Plain RAG", "agent_noverify": "Agent (no self-check)", "agent": "Agent + self-check"}
METRICS = [
    ("accuracy", "Answer accuracy"),
    ("citation_precision", "Citation precision"),
    ("citation_hit", "Citation hit rate"),
    ("retrieval_recall", "Gold page retrieved"),
]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)
out = Path(cfg["paths"]["results_dir"])
df = pd.read_csv(out / "per_question.csv")
# only questions every system has finished, so all bars cover the same questions
n_sys = df["system"].nunique()
complete = df.groupby("qid")["system"].nunique()
df = df[df["qid"].isin(complete[complete == n_sys].index)]
ans = df[df["gold_answer"] != UNANSWERABLE]
systems = [s for s in COLORS if s in set(df["system"])]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

# ---- quality: one small panel per metric, bars = systems ---------------------
fig, axes = plt.subplots(1, len(METRICS), figsize=(3.1 * len(METRICS), 3.4), sharey=True)
for ax, (m, title) in zip(axes, METRICS):
    for i, s in enumerate(systems):
        vals = ans[ans["system"] == s][m].astype(float).tolist()
        mean = sum(vals) / len(vals)
        lo, hi = bootstrap_ci(vals)
        ax.bar(i, mean, width=0.62, color=COLORS[s], edgecolor="white", linewidth=2)
        ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], color=MUTED, capsize=3, lw=1)
        ax.text(i, hi + 0.03, f"{mean:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xticks([])
    ax.set_ylim(0, 1.12)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[s]) for s in systems]
fig.legend(handles, [LABELS[s] for s in systems], loc="lower center", ncol=len(systems), frameon=False)
n = ans["qid"].nunique()
fig.suptitle(f"PaperPilot: quality on {n} answerable questions (error bars: bootstrap 95% CI)", fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(out / "comparison.png", dpi=180)

# ---- cost: LLM calls and latency per question --------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
for ax, (m, title) in zip(axes, [("llm_calls", "LLM calls per question"), ("latency_s", "LLM time per question (s)")]):
    d = df
    data = [d[d["system"] == s][m].astype(float).tolist() for s in systems]
    if not any(data):
        ax.set_visible(False)
        continue
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": INK})
    for patch, s in zip(bp["boxes"], systems):
        patch.set_facecolor(COLORS[s])
        patch.set_edgecolor("white")
    ax.set_xticks(range(1, len(systems) + 1), [LABELS[s].replace(" (", "\n(").replace(" + ", "\n+ ") for s in systems], fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(out / "cost.png", dpi=180)
print(f"Wrote {out / 'comparison.png'} and {out / 'cost.png'}")
