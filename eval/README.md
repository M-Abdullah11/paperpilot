# Evaluation set

`questions.jsonl` holds the hand-checked test questions, one JSON object per line:

```json
{"id": "q001", "question": "...", "answer": "short reference answer",
 "sources": [{"paper_id": "2301.12597", "page": 5}], "type": "numeric", "verified": true}
```

- `sources`: every page where the answer is stated (page numbers as shown by a PDF viewer, starting at 1).
- `type`: `numeric`, `factual`, `method`, `comparison` (needs two papers) or `unanswerable`.
- Unanswerable questions use `"answer": "NOT_IN_CORPUS"` and `"sources": []`.
- Only rows with `"verified": true` are used by `scripts/evaluate.py`.

Target mix (50): ~35 single-paper (numeric/factual/method), ~8 comparison, ~5-7 unanswerable.

How the set was built: `scripts/draft_questions.py` drafts candidates from random passages
(round-robin over all 30 papers). Each draft was then checked against the PDF by hand,
reworded so it does not copy the passage, and its answer/pages corrected where needed.
Unanswerable questions were written by hand.
