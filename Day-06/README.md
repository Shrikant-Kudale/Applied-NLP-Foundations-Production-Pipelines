# Day 06 — Text Classification & Aspect-Based Sentiment Analysis (2026-11-06)

## Linguistic & algorithmic explanation
Intent routing is usually **multi-label**: "refund my duplicate charge" is both `refund` and `billing`. A TF-IDF + logistic regression baseline gives a strong, millisecond-latency reference.
Fine-tuned encoders (DeBERTa-v3, RoBERTa) capture word order and context, helping on negation and paraphrase.
**ABSA** goes beyond document polarity: segment clauses, detect aspect terms, and classify sentiment conditioned on each aspect ("battery lasts two days" ≠ "screen too dim").

## Mathematical foundations
- One-vs-Rest logistic regression: `p(y_j=1|x) = σ(w_j·x + b_j)`, loss `−Σ y log p + (1−y) log(1−p) + λ‖w‖²`.
- Multi-label transformer head: independent sigmoids with `BCEWithLogitsLoss`, threshold `τ_j` tuned per label on validation F1.
- Metrics: micro-F1 weights frequent labels, macro-F1 treats labels equally; report both.
- Net aspect sentiment: `S_a = (n_pos − n_neg) / n_total ∈ [−1, 1]`.

## Production latency vs. accuracy trade-offs
| Model | CPU latency / request | Typical micro-F1 | When to use |
|---|---|---|---|
| TF-IDF + LR | < 1 ms | baseline | Always ship first; fallback |
| DistilRoBERTa | 15–40 ms | +4–8 pts | Moderate load |
| DeBERTa-v3-base | 60–150 ms | +6–12 pts | GPU or ONNX INT8 (Day 14) |
Use the baseline as a confidence gate: only escalate low-margin cases to the transformer.

## Real-world enterprise use cases
- **Contact-centre routing:** auto-assign tickets to billing, technical or retention queues.
- **Product analytics:** aspect-level sentiment dashboards (battery, display, price, support).
- **Quality monitoring:** detect negative support-interaction aspects at scale.

## Files
`baseline_classifier.py`, `transformer_finetune.py`, `aspect_sentiment.py`, `classifier_config.yml`, `data/intents.jsonl`, `data/reviews.jsonl`.
