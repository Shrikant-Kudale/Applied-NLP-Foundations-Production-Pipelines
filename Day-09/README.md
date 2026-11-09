# Day 09 — Extractive & Abstractive Summarization Pipelines (2026-11-09)

## Linguistic & algorithmic explanation
**Extractive** summarisation selects existing sentences; it is faithful by construction but can be disfluent and redundant.
**Abstractive** encoder-decoder models (BART, T5, PEGASUS) generate new text, enabling compression and paraphrase at the risk of hallucination.
TextRank builds a sentence graph weighted by TF-IDF cosine similarity and ranks nodes with PageRank. Long documents exceed the 1,024-token window, so a **sliding-window map-reduce** splits text into overlapping chunks, summarises each (map), then recursively summarises the concatenation (reduce).

## Mathematical foundations
- PageRank: `S(v_i) = (1−d)/N + d Σ_(v_j ∈ In(v_i)) w_ji S(v_j) / Σ_k w_jk`, `d = 0.85`.
- Overlapping windows: `step = window − stride`; chunk count `≈ ⌈(L − stride)/step⌉`.
- ROUGE-N recall: `Σ overlap n-grams / Σ reference n-grams`; ROUGE-L uses the longest common subsequence.
- BERTScore: greedy token matching in embedding space, `R = (1/|x|) Σ_(x_i) max_(y_j) cos(x_i, y_j)`, `F1 = 2PR/(P+R)`.
- Beam search maximises `Σ log p(y_t | y_<t, x)` with length normalisation.

## Production latency vs. accuracy trade-offs
| Method | Latency (1k tokens) | Faithfulness | Fluency |
|---|---|---|---|
| TextRank | ~10 ms CPU | High | Moderate |
| DistilBART | ~0.6 s CPU | Medium | High |
| BART-large (beam 4) | ~1.5 s GPU | Medium | High |
| Map-reduce long docs | O(chunks) | Drifts with recursion depth | High |
Use ROUGE for regression tracking, BERTScore for semantic similarity, and human or NLI-based factuality checks for production sign-off.

## Real-world enterprise use cases
- **Earnings-call and filing digests** for analysts.
- **Clinical handover notes** summarised from long encounters.
- **Meeting and ticket-thread summaries** in support tooling.

## Files
`textrank_extractive.py`, `abstractive_pipeline.py`, `evaluate_summaries.py`, `summarization_config.yml`, `data/articles.jsonl`.
