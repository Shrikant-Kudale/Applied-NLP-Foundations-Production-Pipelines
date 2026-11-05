# Day 05 — Topic Modeling & Unsupervised Clustering: LDA, NMF & BERTopic (2026-11-05)

## Linguistic & algorithmic explanation
Topic models discover latent themes without labels. **LDA** is a generative Bayesian model: each document is a mixture of topics, each topic a distribution over words.
**NMF** factorises the TF-IDF matrix into non-negative document-topic and topic-term matrices, which yields additive, interpretable parts.
**BERTopic** embeds documents with a sentence encoder, reduces dimensionality with UMAP, clusters with HDBSCAN (density-based, supports noise), and labels clusters using class-based TF-IDF.

## Mathematical foundations
- LDA: `θ_d ~ Dir(α)`, `z_dn ~ Cat(θ_d)`, `w_dn ~ Cat(φ_(z_dn))`, `φ_k ~ Dir(η)`; inference by variational Bayes or Gibbs sampling.
- NMF: `V ≈ W H` minimising `‖V − WH‖²_F` with `W, H ≥ 0`.
- Coherence `C_v` uses normalised PMI over sliding windows: `NPMI(w_i,w_j) = ln(P(w_i,w_j)/(P(w_i)P(w_j))) / −ln P(w_i,w_j)`.
- c-TF-IDF: `W_(t,c) = tf_(t,c) · ln(1 + A/tf_t)` where `A` is the mean words per class.

## Production latency vs. accuracy trade-offs
| Method | Fit time (100k docs) | Quality | Notes |
|---|---|---|---|
| LDA (Gensim) | minutes | Moderate, needs k tuning | Bag-of-words ignores semantics |
| NMF | seconds–minutes | Often sharper than LDA on short text | Deterministic with NNDSVD |
| BERTopic | embedding-bound (GPU helps) | Best on short noisy text | Cluster count is emergent; outlier reduction needed |
Tune `k` by coherence, not perplexity; re-run on a weekly cadence and track topic drift.

## Real-world enterprise use cases
- **Support analytics:** discovering emerging issue clusters from ticket text.
- **Voice of customer:** monthly trend reports of complaint themes.
- **Knowledge management:** auto-organising document repositories.

## Files
`lda_nmf_topics.py`, `bertopic_pipeline.py`, `topic_config.yml`, `data/tickets.jsonl`.
