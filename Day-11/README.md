# Day 11 — Extractive Question Answering & Machine Reading Comprehension (2026-11-11)

## Linguistic & algorithmic explanation
Extractive QA encodes `[CLS] question [SEP] context [SEP]` and predicts two distributions over tokens: where the answer **starts** and where it **ends**. The answer is the context substring between the best valid (start, end) pair.
Contexts longer than the model window are split into **overlapping stride windows**; each window is scored independently and the best span across windows wins. SQuAD v2 adds **unanswerable** questions: the model points at `[CLS]`, and inference compares the best span score with the null score.

## Mathematical foundations
- Span score: `s(i,j) = z_start[i] + z_end[j]` subject to `i ≤ j`, `j − i + 1 ≤ L_max`, both inside the context segment.
- Training loss: `L = −½ (log softmax(z_start)[y_s] + log softmax(z_end)[y_e])`.
- Null decision: answerable iff `max_(i,j) s(i,j) − (z_start[CLS] + z_end[CLS]) > τ`; tune `τ` on dev data.
- Windows: step = `max_length − stride − (question tokens + 3)`; with stride 128 an answer is fully contained in at least one window if shorter than the stride.
- Metrics: Exact Match and token-level F1 `= 2PR/(P+R)` over normalised answer tokens.

## Production latency vs. accuracy trade-offs
| Setting | Effect |
|---|---|
| Larger stride | Fewer boundary-cut answers, more windows to score |
| `n_best` 20 → 5 | Faster post-processing, small recall drop |
| Distilled/quantised encoder | 2–4× faster, 1–3 F1 loss |
| Retriever + reader | Reader runs only on top-k passages, bounding cost |
A conservative `τ` reduces hallucinated answers at the expense of coverage; choose it from the cost of a wrong answer.

## Real-world enterprise use cases
- **Policy & HR assistants** answering from handbooks with verbatim, auditable spans.
- **Contract Q&A** (notice period, governing law) with an "not stated" abstention.
- **Technical support** grounded in product manuals.

## Files
`qa_windows.py`, `qa_inference.py`, `qa_config.yml`, `data/squad_style.jsonl`.
