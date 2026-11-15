# Day 15 — Capstone: Enterprise Multilingual Customer Intelligence & Ticket Triage Engine (2026-11-15)

## Linguistic & algorithmic explanation
The capstone composes every prior day into one platform:
1. **Language detection** (Day 10): script ranges + romanized-Hindi markers.
2. **PII redaction** (Day 13) *before* any model, index or log sees the text.
3. **Optional NMT to English** (Day 10) so a single English model stack serves every language.
4. **Hybrid NER** (Day 7): rule-based SKU patterns + transformer entities, rules winning overlaps.
5. **ABSA** (Day 6): clause-level aspect detection and per-aspect sentiment.
6. **Semantic duplicate retrieval** (Day 8): normalised sentence embeddings with a cosine threshold.
7. **BERTopic trends** (Day 5): batch clustering for emerging-issue reports.
8. **FastAPI** (Day 14) endpoints: `/triage`, `/triage/batch`, `/duplicates`, `/trends`, `/health`.

Priority and queue are derived from aspect sentiment, urgency cues and duplicate status.

## Mathematical foundations
- Aspect net sentiment: `S_a = mean_(clauses c ∋ a) [P_pos(c) − P_neg(c)]`.
- Routing: `queue = Q[argmin_a S_a]`; priority = `high` if urgent cue or `min S_a ≤ τ_h`, `medium` if duplicate or `min S_a ≤ τ_m`.
- Duplicate score: `cos(e_new, e_i) ≥ θ` with `θ = 0.85` (tune by precision on a labelled duplicate set).
- SLA model: end-to-end `p95 ≈ Σ stage p95` for sequential stages; parallelise NER and ABSA to approach `max` instead of `sum`.

## Production latency vs. accuracy trade-offs
| Stage | Typical CPU latency | Optimisation |
|---|---|---|
| Language ID + PII | < 2 ms | Pure Python/regex |
| NMT (non-English only) | 300–1000 ms | Cache, batch, distilled model |
| NER (BERT-base) | 40–80 ms | ONNX INT8 (Day 14) |
| ABSA | 30–60 ms per clause | Quantise; skip clauses without aspects |
| Duplicate lookup | 5 ms + ANN | FAISS/HNSW above ~100k tickets |
| Topics | batch/offline | Nightly job, not request path |

## Real-world enterprise use cases
- **Global contact centres:** one queue-routing brain for English, Hindi, Marathi and code-mixed tickets.
- **SaaS customer success:** duplicate suppression and aspect dashboards.
- **Fintech & e-commerce:** PII-safe analytics and incident-trend detection.

## Run (locally, after installing `requirements.txt` and spaCy `en_core_web_sm`)
`uvicorn api:app --port 8000`

## Files
`triage/components.py`, `triage/engine.py`, `api.py`, `triage_config.yml`, `requirements.txt`, `data/sample_tickets.jsonl`.
