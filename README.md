# PaperPilot: Agentic RAG with Verified Page-Level Citations for Scientific Papers

> **Status:** the code is complete and tested. The results section is filled in from a real run of
> `scripts/evaluate.py`; until then its numbers are shown as `[ ]` placeholders.

<!-- After recording the demo, save it as docs/demo.gif and remove these comment markers:
<p align="center"><img src="docs/demo.gif" width="720" alt="PaperPilot demo"></p>
-->

**Contents:** [In plain words](#in-plain-words) · [Abstract](#abstract) · [Method](#2-method) ·
[Results](#4-results) · [Limitations](#6-limitations) · [Getting started (step by step)](#7-getting-started-step-by-step) ·
[Troubleshooting](#8-troubleshooting)

## In plain words

You ask a question such as *"How many learnable queries does the Q-Former in BLIP-2 use?"*.
PaperPilot searches 30 research papers, writes a short answer, and puts a number like `[2]` after
every sentence. Each number points to **one paper and one page**, so you can open the PDF and check
the claim yourself.

The answer looks like this (format only; real answers come from your run):

```
<one or two sentences answering the question> [1].
<another fact from a second paper> [3].

  [1] BLIP-2 (arXiv:2301.12597) p.<page>: "<the passage that supports the sentence>..."
  [3] <paper> (arXiv:<id>) p.<page>: "<passage>..."
```

The project compares two ways of doing this:

| | **Plain RAG (baseline)** | **Agent + self-check** |
|---|---|---|
| Search | once, with your exact words | as many times as needed, with rewritten queries |
| Reading | 6 short passages | can also read whole pages |
| Checking | none | every sentence is checked against the passage it cites; unsupported sentences are fixed or removed |
| Cost | 1 LLM call | several LLM calls |

The research question: **does the extra work make answers and citations more correct, and what does it cost?**
The evaluation measures both on a set of hand-checked questions.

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
model swappable through `config.yaml`. The agent also has a context budget (5,500 prompt tokens by
default, set by the free API tier's per-request limit): when the next call would exceed it, the agent
stops exploring and answers in one compact call from all the evidence it has collected.

**Self-check.** When the agent answers, a verifier call receives each sentence with the passages it
cites and labels it supported or not. Sentences without a citation fail without an LLM call.
Failures are sent back to the agent with the reason; after 2 revisions, unsupported sentences are
removed, so the final answer only contains checked claims (or an abstention).

**Model.** `openai/gpt-oss-120b` (open-weight, reasoning effort "low") via Groq (OpenAI-compatible API), temperature 0. LLM responses are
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
  * *Answer accuracy*: LLM judge (`openai/gpt-oss-120b`) compares with the reference: correct 1, partial 0.5, incorrect 0.
    The judge agreed with my own grades on **[J]%** of a random sample of **[S]** answers (Cohen's κ = **[κ]**).
  * *Citation precision*: share of cited pages that are gold source pages.
  * *Citation hit rate*: share of answers with at least one gold page cited.
  * *Gold page retrieved*: whether any gold page appeared in the evidence at all (separates retrieval failures from citation failures).
  * *Abstention accuracy*: share of unanswerable questions where the system refuses.
  * *Cost*: LLM calls, tokens and LLM time per question (time spent waiting on free-tier rate limits is excluded, so latency reflects the method, not the quota).
* 95% confidence intervals by bootstrap over questions; p-values by paired bootstrap against the baseline.

## 4. Results

| System | Answer acc. | Citation precision | Citation hit | Gold page retrieved | Abstention acc. | LLM calls / q | Median latency |
|---|---|---|---|---|---|---|---|
| Plain RAG | [ ] | [ ] | [ ] | [ ] | [ ] | 1.0 | [ ] s |
| Agent (no self-check) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] s |
| Agent + self-check | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] s |

<!-- After running scripts/plot_results.py, remove these comment markers:
<p align="center"><img src="results/comparison.png" width="900" alt="Quality comparison"></p>
<p align="center"><img src="results/cost.png" width="600" alt="Cost comparison"></p>
-->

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

## 7. Getting started (step by step)

Total time: about 30 minutes of setup and running, plus 2 to 3 hours to check the questions by hand.
You need **Python 3.10 or newer**, **git**, and about **2 GB** of free disk space (PyTorch and the
embedding model). No GPU is needed.

Commands are shown for **Windows (PowerShell)**. On macOS or Linux, use the line marked `# macOS/Linux` where it differs.

### Step 0. Get the code and install

```powershell
git clone https://github.com/M-Abdullah11/paperpilot
cd paperpilot
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

You should see `(.venv)` at the start of your prompt. Run every later command inside this activated
environment, from the `paperpilot` folder. If PowerShell says running scripts is disabled, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

Check the install (no internet or API key needed):

```powershell
pytest
```

Expected: `17 passed`.

### Step 1. Add your free Groq API key

1. Sign in at [console.groq.com](https://console.groq.com), open **API Keys**, click **Create API Key**, and copy it.
2. Make your private settings file from the template:
   ```powershell
   copy .env.example .env             # macOS/Linux: cp .env.example .env
   notepad .env                       # or open it in VS Code
   ```
3. Put your key after the `=` sign, with no quotes or spaces, and save:
   ```
   GROQ_API_KEY=gsk_your_key_here
   ```

`.env` is listed in `.gitignore`, so git will never upload it. **Never paste the key into code,
`config.yaml`, an issue, or a chat.** Check that it works and see which models your key can use:

```powershell
python scripts/ask.py --list-models
```

If `openai/gpt-oss-120b` is not in the list, open `config.yaml` and set `llm.model` and
`judge.model` to a model that is.

### Step 2. Download and prepare the papers

```powershell
python scripts/ingest.py
```

What happens: the script checks each arXiv ID in `data/papers.csv` against its real title, downloads
the 30 PDFs into `data/pdfs/` (about 2 minutes, because arXiv asks for a pause between downloads),
reads every page, and cuts the text into chunks.

Expected output ends with a line like `Wrote <number> chunks from <number> pages of 30 papers`.
If you see a `WARNING <id>: expected ... but arXiv says ...` line, that arXiv ID is wrong: fix it in `data/papers.csv`
and run the script again (downloaded PDFs are not downloaded twice).

### Step 3. Build the search index

```powershell
python scripts/build_index.py
```

The first run downloads the embedding model `BAAI/bge-small-en-v1.5` (about 130 MB) from Hugging Face.
It then turns every chunk into a vector and saves the index in `data/index/`.
Expected: `Indexed <number> chunks with BAAI/bge-small-en-v1.5 in <seconds>s` (a few minutes on a laptop CPU).

### Step 4. Ask a question

```powershell
python scripts/ask.py "What masking ratio does MAE use?" --system baseline
python scripts/ask.py "What masking ratio does MAE use?" --system agent --trace
```

You get the answer, the cited passages with paper and page, and how many LLM calls it took.
`--trace` also prints the agent's steps: each search, each page it read, and the self-check result.
The three systems are `baseline`, `agent_noverify` (agent without the self-check) and `agent`.

### Step 5. Build the test questions (the important manual step)

```powershell
python scripts/draft_questions.py
```

This writes about 50 **draft** questions to `eval/questions_draft.jsonl`, each with the page it came
from. An LLM wrote them, so they can be wrong. Go through them with the review tool:

```powershell
python scripts/review_questions.py
```

For each draft it shows the question, the proposed answer, the source passage, and a link that opens
the PDF at the right page. Check the answer in the PDF, then press `k` to keep it or `s` to skip it.
When you keep one, reword the question in your own words (so it does not copy the passage), and fix
the answer and pages if needed (list every page where the answer appears). Kept questions are saved to
`eval/questions.jsonl`. Press `q` to stop at any time; running it again continues where you stopped.

Then add about 5 questions whose answer is **not** in any of the papers, for example about a paper
that is not in the list. Answer them with `NOT_IN_CORPUS`. They test whether the system admits it
does not know:

```powershell
python scripts/review_questions.py --add
```

Aim for about 50 questions in total. If you kept too few, draft more into a separate file and review those:

```powershell
python scripts/draft_questions.py --n-single 20 --n-compare 5 --seed 2 --out eval/more_drafts.jsonl
python scripts/review_questions.py --drafts eval/more_drafts.jsonl
```

The file format is in [`eval/README.md`](eval/README.md).

### Step 6. Run the evaluation

```powershell
python scripts/evaluate.py --limit 3        # quick test on 3 questions first
python scripts/evaluate.py                  # the full run
python scripts/plot_results.py
```

The full run takes 20 to 60 minutes, depending on Groq's free-tier limits. It saves after every answer,
so if it stops (rate limit, lost connection), run the same command again and it continues where it
stopped. Every LLM reply is cached in `.cache/`, so a rerun gives the same answers for free.

What you get in `results/`:

| File | What it holds |
|---|---|
| `per_question.csv` | one row per question and system: answer, judge grade, cited pages, cost |
| `summary.csv` | the averages, 95% confidence intervals and p-values for the results table above |
| `traces.jsonl` | every step the agent took, for the error analysis |
| `comparison.png`, `cost.png` | the charts |

### Step 7. Check the judge (15 minutes)

An LLM grades the answers, so measure how far you can trust it:

```powershell
python scripts/judge_agreement.py --export 25
```

Open `results/judge_sample.csv`, hide the `judge_label` column, and fill in `human_label` with
`correct`, `partial` or `incorrect` for each answer. Then run:

```powershell
python scripts/judge_agreement.py
```

It prints the agreement and Cohen's kappa. Put both numbers in section 3.

### Step 8. Fill in this README and record the demo

1. Copy the numbers from `results/summary.csv` into the results table and the abstract, replacing every `[ ]`.
2. Write the findings and error analysis (sections 4 and 5) from your own results and traces.
3. Remove the comment markers around the chart images in section 4.
4. Start the demo and record 20 to 30 seconds of asking a question and opening the sources and trace
   (on Windows, [ScreenToGif](https://www.screentogif.com) is free). Save it as `docs/demo.gif` and
   remove the comment markers at the top of this file.
   ```powershell
   streamlit run app.py
   ```
5. Commit and push:
   ```powershell
   git add README.md results eval/questions.jsonl docs/demo.gif
   git commit -m "Add evaluation results, charts and demo"
   git push
   ```

### Changing the model

Everything is set in [`config.yaml`](config.yaml). To use OpenRouter, put `OPENROUTER_API_KEY=...`
in `.env` and set `llm.provider: openrouter` and an OpenRouter model name. Any OpenAI-compatible
server works, including a local Ollama (`provider: custom`). Keep the judge model the same across
all runs you compare.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Set GROQ_API_KEY in your environment or in a .env file` | `.env` is missing or is not in the `paperpilot` folder, or the line has a typo. See Step 1. |
| `401` / `invalid api key` | The key was copied incompletely. Create a new one at console.groq.com. |
| `Request too large for your API tier` (HTTP 413) | The prompt plus `llm.max_tokens` is above your tier's tokens-per-minute limit. Lower `agent.context_budget_tokens` (e.g. to 4500) in `config.yaml`. |
| `429` / `rate limit` | The free tier allows a limited number of requests per minute and per day. The script waits and retries; if the daily limit is used up, run it again the next day and it continues. |
| `model ... does not exist` / `decommissioned` | Run `python scripts/ask.py --list-models` and set a listed model in `config.yaml`. |
| `Index and chunks.jsonl are out of sync` | You re-ran `ingest.py`. Run `build_index.py` again. |
| `No module named paperpilot` / `streamlit` | The virtual environment is not active. Run `.venv\Scripts\activate`. |
| Downloads from Hugging Face or arXiv fail | Check your internet connection or VPN and run the step again. |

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
