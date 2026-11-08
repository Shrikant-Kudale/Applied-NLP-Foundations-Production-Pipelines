# Day 08 — Contextual Embeddings, Sentence-Transformers & Semantic Search (2026-11-08)

## Linguistic & algorithmic explanation
Contextual encoders produce a different vector for each word occurrence, resolving polysemy (`bank`). Sentence-Transformers pool token states into one vector per text trained with contrastive objectives so paraphrases land close.
- **Bi-encoder:** query and document encoded independently; document vectors precomputed → ANN search over millions in milliseconds.
- **Cross-encoder:** query and document concatenated and scored jointly with full cross-attention; far more accurate but `O(candidates)` forward passes, so used only to re-rank the top-k.
- **Matryoshka Representation Learning (MRL):** the loss is applied at nested prefix sizes (e.g., 64/128/256/768), so truncating the vector keeps most quality and cuts memory and latency.

## Mathematical foundations
- Cosine: `cos(u,v) = u·v / (‖u‖‖v‖)`; for unit vectors equals the dot product.
- InfoNCE: `L = −log exp(s(q,d⁺)/τ) / Σ_j exp(s(q,d_j)/τ)`.
- MRL loss: `Σ_(m ∈ M) c_m · L(W_(1:m) z)` over nested dimensions `M`.
- Dedup: build graph with edge when `cos ≥ θ`; connected components (union-find) form duplicate groups.
- Recall@k = |relevant ∩ top-k| / |relevant|.

## Production latency vs. accuracy trade-offs
| Choice | Effect |
|---|---|
| 768 → 128 dims (MRL) | 6× less memory, ~2–4% recall loss, faster ANN |
| Bi-encoder only | ~5 ms per query with ANN |
| + Cross-encoder rerank (top 10) | +30–80 ms, notable precision@1 gain |
| `θ` for dedup | High θ = safe merges, low θ = aggressive merging (needs review queue) |

## Real-world enterprise use cases
- **Knowledge-base search** that understands "double charge" ≈ "duplicate payment".
- **Ticket deduplication** to collapse repeat incidents.
- **Customer feedback clustering** for product teams.

## Files
`semantic_search.py`, `dedup_cluster.py`, `search_config.yml`, `data/corpus.jsonl`.
