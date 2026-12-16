# PaperPilot: Agentic RAG with Verified Page-Level Citations for Scientific Papers

> **Status:** code complete; results below are filled in from `results/summary.csv` after running the evaluation.
> Every number in this README comes from a real run of `scripts/evaluate.py`.

<p align="center"><img src="docs/demo.gif" width="720" alt="PaperPilot demo"></p>

## Abstract

Large language models answer questions about research papers fluently, but they often cite the wrong
source or state things the source never says. PaperPilot is a question-answering system over 30 arXiv
papers on vision and multimodal LLMs that must back every sentence with a specific paper and page.
We compare a plain retrieval-augmented generation (RAG) baseline with an agent that can rewrite its
query, retrieve again, read whole pages, and check each of its own claims against the cited passage
before answering. On a hand-checked set of **[N]** questions, the agent with self-check reaches
**[X]%** answer accuracy and **[Y]%** citation precision, against **[X0]%** and **[Y0]%** for the baseline,
at **[K]x** the number of LLM calls. An ablation without the self-check isolates how much of the gain
comes from verification and how much from multi-step retrieval.

## 1. Problem

Given a question *q* and a corpus of papers split into pages, return an answer *a* in which every
factual sentence cites one or more (paper, page) pairs that support it. Two things are measured:

* **Is the answer right?** (answer accuracy against a hand-checked reference)
* **Are the citations right?** (do the cited pages contain the answer?)

The second matters as much as the first: a correct answer with a wrong citation cannot be checked
by the reader, and in research that is almost as bad as a wrong answer.

## 2. Method

```
            ┌──────────── ingest ────────────┐      ┌──── index ────┐
 arXiv IDs ─► PDF ─► text per page ─► chunks ├─────►│ bge-small     │
            │ (PyMuPDF)   (180 words, 40     │      │ + FAISS (IP)  │
            │              overlap, never    │      └──────┬────────┘
            │              crosses a page)   │             │
            └────────────────────────────────┘             │
                                                           ▼
  Baseline:  question ─► top-6 chunks ─► LLM ─► answer with [n] citations

  Agent:     question ─► top-6 chunks ─► ┌─► LLM picks action ──────────────┐
                                         │   search(new query, paper?)     │
                                         │   read_page(paper, page)        │
                                         │   answer(text)                  │
                                         └───────────◄─────────────────────┘
                                                     │ answer
                                                     ▼
                                     self-check: one verifier call labels every
                                     sentence supported / not supported by the
                                     passages it cites ─► unsupported? send back
                                     (≤2 times), then prune what is still unsupported
```

**Ingestion.** Text is extracted page by page with PyMuPDF. Chunks never cross a page boundary,
so every chunk maps to exactly one (paper, page) and citations are exact. Each arXiv ID is checked
against the title the arXiv API returns, which catches a wrong ID before it pollutes the index.

**Retrieval.** Chunks are embedded with `BAAI/bge-small-en-v1.5` (33M parameters, runs on CPU) and
stored in an exact inner-product FAISS index. Vectors are L2-normalised, so inner product equals
cosine similarity. At this scale (a few thousand chunks) exact search takes milliseconds, so an
approximate index would add error for no gain.

**Baseline.** Retrieve the top 6 chunks for the raw question, number them [1]..[6], and ask the LLM to
answer using only those passages, citing a number after every sentence, or to abstain.

**Agent.** The same LLM works in a loop of JSON actions (search, read_page, answer) with a budget of
8 steps. Evidence from all steps is numbered globally, so a citation always resolves to one
(paper, page). A JSON action protocol (instead of provider-specific function calling) keeps the
model swappable through `config.yaml`.

**Self-check.** When the agent answers, a verifier call receives each sentence with the passages it
cites and labels it supported or not. Sentences without a citation fail without an LLM call.
Failures are sent back to the agent with the reason; after 2 revisions, unsupported sentences are
removed, so the final answer only contains checked claims (or an abstention).

**Model.** `[MODEL]` via `[PROVIDER]` (OpenAI-compatible API), temperature 0. LLM responses are
cached on disk, so re-running the evaluation reproduces the same outputs.

## 3. Experimental setup

* **Corpus:** 30 arXiv papers on vision transformers, vision-language pre-training, multimodal LLMs,
  MLLM benchmarks, and segmentation/detection (list in [`data/papers.csv`](data/papers.csv)),
  **[P]** pages, **[C]** chunks.
* **Questions:** **[N]** questions written with help from an LLM and then checked by hand against the
  PDFs: **[a]** single-paper factual/numeric, **[b]** cross-paper comparison, **[c]** unanswerable
  (the answer is not in the corpus). See [`eval/README.md`](eval/README.md).
* **Systems:** Plain RAG, Agent without self-check (ablation), Agent with self-check.
* **Metrics:**
  * *Answer accuracy*: LLM judge (`[JUDGE MODEL]`) compares with the reference: correct 1, partial 0.5, incorrect 0.
    The judge agreed with my own grades on **[J]%** of a random sample of **[S]** answers (Cohen's κ = **[κ]**).
  * *Citation precision*: share of cited pages that are gold source pages.
  * *Citation hit rate*: share of answers with at least one gold page cited.
  * *Gold page retrieved*: whether any gold page appeared in the evidence at all (separates retrieval failures from citation failures).
  * *Abstention accuracy*: share of unanswerable questions where the system refuses.
  * *Cost*: LLM calls, tokens and latency per question.
* 95% confidence intervals by bootstrap over questions; p-values by paired bootstrap against the baseline.

## 4. Results

| System | Answer acc. | Citation precision | Citation hit | Gold page retrieved | Abstention acc. | LLM calls / q | Median latency |
|---|---|---|---|---|---|---|---|
| Plain RAG | [ ] | [ ] | [ ] | [ ] | [ ] | 1.0 | [ ] s |
| Agent (no self-check) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] s |
| Agent + self-check | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] s |

<p align="center"><img src="results/comparison.png" width="900" alt="Quality comparison"></p>
<p align="center"><img src="results/cost.png" width="600" alt="Cost comparison"></p>

**Findings.** *(Write 3 to 4 short findings from your real numbers. Things to look at:)*
1. Where did the agent help most: single-paper numeric questions, or comparisons? (`qtype` column in `results/per_question.csv`)
2. How much of the citation-precision gain comes from the self-check alone (agent vs. agent without self-check)?
3. Did the self-check cause false abstentions (correct answers pruned away)? (`false_abstention_rate` in `summary.csv`)
4. What did the extra accuracy cost in calls and latency?

## 5. Error analysis

*(Pick 3 to 5 failures from `results/traces.jsonl` and say what went wrong. Typical categories:
retrieval miss, answer in a table or figure that PDF text extraction garbled, right page but wrong
number, verifier too strict or too lenient, the agent looping on searches.)*

## 6. Limitations

* **Small evaluation set.** With ~50 questions the confidence intervals are wide; differences of a
  few points are not significant.
* **LLM-assisted questions.** Drafts came from single passages, which can favour retrieval that
  matches the passage's wording. I reworded every question to reduce this, but some bias remains.
* **LLM judge.** Answer accuracy is graded by an LLM; agreement with human grades is reported above
  but is not perfect. The verifier and the judge may share the same model's blind spots.
* **Text only.** Figures and most tables are lost in PDF text extraction, so questions whose answer
  is only in a figure cannot be answered.
* **Page-level citations** are checked, not sentence-level spans.

## 7. How to run

```bash
git clone https://github.com/<you>/paperpilot && cd paperpilot
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your GROQ_API_KEY (free at console.groq.com) in .env

python scripts/ingest.py         # download 30 PDFs, extract pages, chunk  -> data/chunks.jsonl
python scripts/build_index.py    # embed + FAISS                           -> data/index/
python scripts/ask.py "What masking ratio does MAE use?" --system agent --trace
python scripts/ask.py --list-models              # see which models your key can use

python scripts/draft_questions.py                # drafts to check by hand -> eval/questions_draft.jsonl
python scripts/evaluate.py                       # -> results/per_question.csv, summary.csv
python scripts/plot_results.py                   # -> results/comparison.png, cost.png
python scripts/judge_agreement.py --export 25    # grade a sample yourself, then run without --export

streamlit run app.py                             # demo
pytest                                           # unit tests (no network or API key needed)
```

Swap the model or provider in `config.yaml` (`llm.provider`, `llm.model`). Any OpenAI-compatible
endpoint works, including a local Ollama server.

## Repository layout

```
src/paperpilot/  ingest.py  index.py  llm.py  rag.py (baseline)  agent.py  metrics.py  pipeline.py
scripts/         ingest, build_index, ask, draft_questions, evaluate, plot_results, judge_agreement
eval/            questions.jsonl (hand-checked test set)
results/         per_question.csv, summary.csv, traces.jsonl, charts
app.py           Streamlit demo
tests/           unit tests with a scripted fake LLM
```

## References

Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, 2020.
Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, 2023.
Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, 2024.
Gao et al., *Enabling Large Language Models to Generate Text with Citations (ALCE)*, 2023.
