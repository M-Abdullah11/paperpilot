"""Step 4: the agentic system.

Loop (each step is one LLM call that returns a JSON action):
    search(query, paper?)   -> rewrite the query and retrieve again
    read_page(paper, page)  -> read a whole page around a promising chunk
    answer(text)            -> propose an answer with [n] citations
After `answer`, a separate verifier call checks each sentence against the
passages it cites. Unsupported sentences are sent back to the agent to fix
(search more, or drop the claim). If the budget runs out, unsupported
sentences are removed, so the final answer only contains checked claims.

Why a JSON action loop instead of native function calling? It behaves the same
on every OpenAI-compatible provider and every open-weight model, so the model
can be swapped in config.yaml without touching code.
"""
from __future__ import annotations

import json
import time

from .index import Retriever
from .llm import LLM, LLMError, Usage, estimate_tokens, parse_json_loose
from .rag import ANSWER_RULES, NOT_FOUND, Answer, Evidence, _diff, parse_citations, split_sentences

AGENT_SYSTEM = f"""You are PaperPilot, a careful research assistant that answers questions about a fixed
collection of scientific papers on computer vision and multimodal LLMs.

You work in steps. At each step reply with ONE JSON object and nothing else:
  {{"thought": "<short reasoning>", "action": "search", "args": {{"query": "<new query>", "paper": "<optional paper name or arXiv id>"}}}}
  {{"thought": "...", "action": "read_page", "args": {{"paper": "<paper name or arXiv id>", "page": <int>}}}}
  {{"thought": "...", "action": "answer", "args": {{"text": "<final answer with [n] citations>"}}}}

Strategy:
- The first search results are already given. If they do not clearly answer the question, rewrite
  the query (use technical terms, the method name, or the likely section, e.g. "ablation", "Table")
  and search again. Use the "paper" filter when the question is about one specific paper.
- When a passage looks relevant but is cut off, or numbers come from a table, use read_page.
- For comparisons between papers, gather evidence from each paper before answering.
- Answer as soon as every part of the question is supported by evidence.

{ANSWER_RULES}

Papers in the collection:
{{paper_list}}"""

VERIFY_SYSTEM = """You check whether claims are supported by their cited passages.
For each numbered sentence, decide if the cited passages state or directly imply it.
Paraphrase is fine; anything not in the cited passages (extra numbers, names, conclusions) is not.
Sentences that say the information could not be found count as supported.
Reply with JSON: {"results": [{"i": <sentence number>, "supported": true|false, "reason": "<short>"}]}"""


class PaperAgent:
    def __init__(self, retriever: Retriever, llm: LLM, cfg: dict, verify: bool = True):
        self.r = retriever
        self.llm = llm
        self.top_k = cfg["retrieval"]["top_k"]
        self.max_steps = cfg["agent"]["max_steps"]
        self.max_revisions = cfg["agent"]["max_revisions"] if verify else 0
        self.page_chars = cfg["agent"]["read_page_chars"]
        self.search_k = cfg["agent"].get("search_k", self.top_k)
        # Prompt-size budget per call. Free API tiers reject requests whose prompt + max_tokens
        # exceed a tokens-per-minute cap, so when the conversation would pass this budget the
        # agent stops exploring and answers from the evidence it has.
        self.budget = cfg["agent"].get("context_budget_tokens", 6000)
        self.verify = verify
        papers = "\n".join(f"- {name} (arXiv:{pid}): {title}" for pid, (name, title) in sorted(self.r.papers.items()))
        self.system_prompt = AGENT_SYSTEM.replace("{paper_list}", papers)

    # ---- evidence bookkeeping -------------------------------------------------
    def _add(self, evidence: list[Evidence], seen: dict, paper_id, paper_name, page, text, kind) -> tuple[Evidence, bool]:
        key = (paper_id, page, text[:80]) if kind == "chunk" else (paper_id, page, "PAGE")
        if key in seen:
            return seen[key], False
        e = Evidence(len(evidence) + 1, paper_id, paper_name, page, text, kind)
        evidence.append(e)
        seen[key] = e
        return e, True

    def _search(self, query: str, paper: str | None, evidence, seen, k: int | None = None) -> str:
        pid = self.r.resolve_paper(paper) if paper else None
        if paper and not pid:
            return f"Unknown paper '{paper}'. Use a name or arXiv id from the list."
        hits = self.r.search(query, k=k or self.search_k, paper_id=pid)
        lines = []
        for h in hits:
            e, new = self._add(evidence, seen, h.chunk.paper_id, h.chunk.paper_name, h.chunk.page, h.chunk.text, "chunk")
            lines.append(e.render() if new else f"[{e.n}] (already shown: {e.paper_name}, page {e.page})")
        return "Search results:\n\n" + "\n\n".join(lines) if lines else "No results."

    def _read_page(self, paper: str, page, evidence, seen) -> str:
        pid = self.r.resolve_paper(str(paper))
        try:
            page = int(page)
        except (TypeError, ValueError):
            return "read_page needs an integer page."
        text = self.r.get_page(pid, page, self.page_chars) if pid else None
        if text is None:
            return f"No text for paper '{paper}' page {page}."
        name = self.r.papers[pid][0]
        e, new = self._add(evidence, seen, pid, name, page, text, "page")
        return e.render() if new else f"[{e.n}] already contains this page."

    # ---- verification ---------------------------------------------------------
    def check(self, text: str, evidence: list[Evidence]) -> list[dict]:
        """Return one record per sentence: {sentence, cites, supported, reason}."""
        by_n = {e.n: e for e in evidence}
        sentences = split_sentences(text)
        records, to_check = [], []
        for i, s in enumerate(sentences, start=1):
            cites = [n for n in parse_citations(s) if n in by_n]
            rec = {"i": i, "sentence": s, "cites": cites, "supported": None, "reason": ""}
            if NOT_FOUND.lower()[:20] in s.lower():
                rec.update(supported=True, reason="abstention")
            elif not cites:
                rec.update(supported=False, reason="no citation")
            else:
                to_check.append(rec)
            records.append(rec)
        if to_check:
            blocks = []
            n_cites = sum(len(r["cites"]) for r in to_check)
            per_passage = max(400, min(2500, self.budget * 4 // max(n_cites, 1)))
            for rec in to_check:
                passages = "\n".join(by_n[n].render(max_chars=per_passage) for n in rec["cites"])
                blocks.append(f"Sentence {rec['i']}: {rec['sentence']}\nCited passages:\n{passages}")
            out = self.llm.chat_json(
                [{"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": "\n\n---\n\n".join(blocks)}]
            )
            verdicts = {int(v["i"]): v for v in out.get("results", []) if "i" in v}
            for rec in to_check:
                v = verdicts.get(rec["i"], {"supported": False, "reason": "verifier gave no verdict"})
                rec["supported"] = bool(v.get("supported"))
                rec["reason"] = v.get("reason", "")
        return records

    # ---- main loop ------------------------------------------------------------
    def _force_answer(self, question: str, evidence: list[Evidence]) -> str:
        """Answer from the collected evidence in one compact call (no conversation history)."""
        if not evidence:
            return NOT_FOUND
        per_item = max(300, min(2500, (self.budget - 600) * 4 // len(evidence)))
        passages = "\n\n".join(e.render(max_chars=per_item) for e in evidence)
        return self.llm.chat(
            [
                {"role": "system", "content": "You answer questions about scientific papers.\n" + ANSWER_RULES},
                {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}\nAnswer:"},
            ]
        ).strip() or NOT_FOUND

    def _final_check(self, text: str, evidence: list[Evidence], trace: list[dict]) -> str:
        checks = self.check(text, evidence)
        kept = [c["sentence"] for c in checks if c["supported"]]
        trace.append({"step": "final_check", "verification": checks})
        return " ".join(kept) if kept else NOT_FOUND

    def answer(self, question: str) -> Answer:
        t0 = time.time()
        before = Usage(**vars(self.llm.usage))
        evidence: list[Evidence] = []
        seen: dict = {}
        trace: list[dict] = []

        first = self._search(question, None, evidence, seen, k=self.top_k)
        trace.append({"step": "search", "query": question, "found": [e.n for e in evidence]})
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Question: {question}\n\n{first}\n\nWhat is your next action?"},
        ]

        final_text, revisions, steps, stop_reason = None, 0, 0, "step budget used up"
        try:
            while steps < self.max_steps:
                if estimate_tokens(messages) > self.budget:
                    stop_reason = "context budget reached"
                    break
                steps += 1
                raw = self.llm.chat(messages, json_mode=True)
                try:
                    act = parse_json_loose(raw)
                except ValueError as e:  # bad JSON: tell the model and continue
                    trace.append({"step": "invalid_reply", "error": str(e)[:200]})
                    messages.append({"role": "user", "content": "Invalid reply. Reply with ONE JSON object."})
                    continue
                messages.append({"role": "assistant", "content": json.dumps(act)})
                action, args = act.get("action"), act.get("args", {}) or {}
                step = {"step": action, "thought": act.get("thought", ""), **{k: v for k, v in args.items() if k != "text"}}

                if action == "search":
                    n0 = len(evidence)
                    obs = self._search(str(args.get("query", question)), args.get("paper"), evidence, seen)
                    step["found"] = [e.n for e in evidence[n0:]]
                elif action == "read_page":
                    n0 = len(evidence)
                    obs = self._read_page(args.get("paper", ""), args.get("page"), evidence, seen)
                    step["found"] = [e.n for e in evidence[n0:]]
                elif action == "answer":
                    text = str(args.get("text", "")).strip()
                    step["draft"] = text
                    if not self.verify:
                        final_text = text
                        trace.append(step)
                        break
                    checks = self.check(text, evidence)
                    bad = [c for c in checks if not c["supported"]]
                    step["verification"] = checks
                    if not bad:
                        final_text = text
                        trace.append(step)
                        break
                    if revisions >= self.max_revisions:
                        kept = [c["sentence"] for c in checks if c["supported"]]
                        final_text = " ".join(kept) if kept else NOT_FOUND
                        step["pruned"] = [c["sentence"] for c in bad]
                        trace.append(step)
                        break
                    revisions += 1
                    obs = "Self-check failed for these sentences:\n" + "\n".join(
                        f"- \"{c['sentence']}\" ({c['reason']})" for c in bad
                    ) + "\nFind evidence that supports them (search / read_page), or remove them. Then answer again."
                else:
                    obs = "Unknown action. Use search, read_page or answer."
                trace.append(step)
                messages.append({"role": "user", "content": obs + "\n\nWhat is your next action?"})

            if final_text is None:  # budget exhausted: answer from what we have in one compact call
                final_text = self._force_answer(question, evidence)
                trace.append({"step": "forced_answer", "reason": stop_reason, "draft": final_text})
                if self.verify:
                    final_text = self._final_check(final_text, evidence, trace)
        except LLMError as e:  # API failure: record it visibly instead of hiding it
            trace.append({"step": "error", "error": str(e)})
            final_text = f"{NOT_FOUND} (LLM error: {e})"

        return Answer(
            question=question,
            text=final_text,
            evidence=evidence,
            system="agent" if self.verify else "agent_noverify",
            trace=trace,
            usage=_diff(self.llm.usage, before),
            latency_s=time.time() - t0,
        )
