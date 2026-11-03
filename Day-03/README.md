# Day 03 — Static & Subword Embeddings: Word2Vec, GloVe & FastText (2026-11-03)

## Linguistic & algorithmic explanation
The distributional hypothesis says a word's meaning is characterised by the company it keeps. Word2Vec learns dense vectors
by predicting context words (skip-gram) or the centre word (CBOW). GloVe factorises global co-occurrence statistics.
FastText represents a word as the sum of its character n-gram vectors, so misspellings (`medicne`) and morphologically rich
forms land near their correct neighbours even when never seen in training.

## Mathematical foundations
- Skip-gram with negative sampling: `L = log σ(u_o · v_c) + Σ_(k=1..K) E_(w~P_n) [log σ(−u_w · v_c)]`, noise `P_n(w) ∝ f(w)^(3/4)`.
- Gradients per pair: `∂L/∂v_c = (σ(u·v_c) − y) u`, `∂L/∂u = (σ(u·v_c) − y) v_c`.
- GloVe: `J = Σ_(i,j) f(X_ij) (w_i·w̃_j + b_i + b̃_j − ln X_ij)²`, `f(x) = min(1, (x/x_max)^0.75)`.
- FastText: `v_w = (1/|G_w|) Σ_(g ∈ G_w) z_g`, with `G_w` the 3–6-grams of `<word>` plus the word itself.

## Production latency vs. accuracy trade-offs
| Model | Training cost | OOV handling | Memory |
|---|---|---|---|
| Word2Vec | Low | Fails on unseen words | V × d |
| GloVe | Co-occurrence matrix pass | Fails on unseen words | V × d |
| FastText | ~2–4× Word2Vec | Subword recovery | + hashed bucket table (2M × d) |
Static vectors are polysemy-blind (`bank`); contextual models (Day 08) fix this at 10–100× inference cost.

## Real-world enterprise use cases
- **Query expansion** in search using nearest neighbours of domain terms.
- **Typo-robust matching** of product and drug names (FastText).
- **Feature initialisation** for lightweight classifiers on edge devices without GPUs.

## Files
`sgns_scratch.py`, `fasttext_gensim.py`, `embedding_config.yml`, `data/corpus.jsonl`.
