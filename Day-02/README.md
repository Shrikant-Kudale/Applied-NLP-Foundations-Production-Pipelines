# Day 02 — Bag-of-Words, TF-IDF & BM25 Ranking (2026-11-02)

## Linguistic & algorithmic explanation
Lexical models treat a document as a multiset of terms. They ignore word order but remain unbeatable for exact-match
requirements: error codes, SKUs, statute numbers and product names. TF-IDF rewards terms frequent in a document but rare in the
collection; BM25 refines this with term-frequency saturation and document-length normalisation.

## Mathematical foundations
- Sublinear TF: `tf(t,d) = 1 + ln(count(t,d))` for `count > 0`, damping repeated-term spam.
- Smoothed IDF: `idf(t) = ln((1+N)/(1+df(t))) + 1`.
- Cosine similarity on L2-normalised vectors: `cos(q,d) = q · d`.
- Okapi BM25: `score(D,Q) = Σ IDF(q_i) · f(q_i,D)(k1+1) / (f(q_i,D) + k1(1 − b + b|D|/avgdl))` with `IDF = ln(1 + (N−n+0.5)/(n+0.5))`.
  `k1` controls saturation (1.2–2.0), `b` controls length normalisation (0 = none, 1 = full).
- Reciprocal Rank Fusion: `RRF(d) = Σ_r 1/(k + rank_r(d))`, `k = 60`.

## Production latency vs. accuracy trade-offs
| Approach | Latency (1M docs) | Strength | Weakness |
|---|---|---|---|
| Inverted index + BM25 | ~5–20 ms | Exact terms, explainable | No synonyms |
| Sparse TF-IDF matrix (SciPy) | ~50–200 ms | Simple, in-process | Memory-bound at scale |
| Char n-gram TF-IDF | ~2× word index | Typo tolerance | Larger index |
| Hybrid BM25 + dense (Day 08) | +1 ANN lookup | Best recall | Two systems to operate |

## Real-world enterprise use cases
- **Helpdesk deflection:** BM25 over KB articles as the first-stage retriever.
- **E-commerce search:** SKU and model-number matching with char n-gram fallback for typos.
- **Compliance:** retrieving clauses mentioning exact regulation identifiers.

## Files
`lexical_scratch.py`, `sklearn_search.py`, `search_config.yml`, `data/kb_articles.jsonl`, `data/queries.jsonl`.
