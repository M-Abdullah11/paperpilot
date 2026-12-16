"""Ask one question from the command line.

    python scripts/ask.py "How many image-text pairs was CLIP trained on?" --system agent --trace
    python scripts/ask.py --list-models
"""
import argparse
import json

import _path  # noqa: F401
from paperpilot.config import load_config
from paperpilot.llm import LLM
from paperpilot.pipeline import SYSTEMS, ask

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("--system", default="agent", choices=SYSTEMS)
ap.add_argument("--trace", action="store_true", help="print the agent's steps")
ap.add_argument("--list-models", action="store_true", help="list models your API key can use")
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_config(args.config)

if args.list_models:
    print("\n".join(LLM.from_config(cfg).list_models()))
    raise SystemExit
if not args.question:
    ap.error("give a question")

a = ask(args.question, args.system, cfg)
for t in a.trace:
    if t.get("step") == "error":
        print(f"\nERROR: {t['error']}")
print(f"\n{a.text}\n")
for e in a.citations():
    print(f"  [{e.n}] {e.paper_name} (arXiv:{e.paper_id}) p.{e.page}: {e.text[:160]}...")
print(f"\n{a.usage.calls} LLM calls, {a.latency_s:.1f}s")
if args.trace:
    print(json.dumps(a.trace, indent=2)[:6000])
