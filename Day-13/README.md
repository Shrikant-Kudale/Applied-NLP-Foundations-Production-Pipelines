# Day 13 — Domain-Specific NLP: Clinical, Legal & Financial Text Mining (2026-11-13)

## Linguistic & algorithmic explanation
- **Clinical:** negation changes meaning ("denies chest pain"). NegEx-style logic detects pre-/post-negation triggers inside a bounded window, stops at terminators ("but"), ignores pseudo-negations ("no change"), and augments with dependency scope (entity governed by a negated head). **Experiencer** (patient vs. family) and **temporality** (current vs. historical) are tracked in the same pass.
- **Financial:** FinBERT, fine-tuned on financial text, understands that "liability rose" is negative though general sentiment models say neutral. Lexical cues act as a guardrail.
- **Legal:** deontic modality (`shall`, `shall not`, `may`, `provided that`) turns sentences into obligations, prohibitions, permissions and conditions; clause-type cues plus a risk classifier prioritise review.
- **Privacy:** HIPAA Safe Harbor and GDPR require removing direct identifiers. Regex with checksum validation (Luhn for cards) limits false positives; NER catches names and places; pseudonymisation replaces values with salted-hash tokens that stay joinable.

## Mathematical foundations
- Window negation: entity `e` at position `i` is negated if a trigger exists in `[i−w, i)` with no terminator between.
- Sentiment score: `s = P(pos) − P(neg) ∈ [−1,1]`; headline signal `S = Σ w_k s_k / Σ w_k`.
- Luhn check: double every second digit from the right, subtract 9 if > 9, valid iff the sum `≡ 0 (mod 10)`.
- Redaction metrics: recall on identifiers is the primary KPI (`FN` = leaked PII); precision secondary.

## Production latency vs. accuracy trade-offs
| Component | Latency | Risk |
|---|---|---|
| Regex + checksum | < 1 ms | Misses obfuscated formats |
| spaCy NER | ~5 ms | Misses uncommon names |
| FinBERT | 40–90 ms CPU | Domain drift on novel instruments |
| Clinical NER (scispaCy/transformer) | 20–100 ms | Needs local validation |
For privacy, optimise recall and keep a human-review path; never send unredacted text to external services.

## Real-world enterprise use cases
- **Hospitals:** cohort selection excluding negated or family-history findings.
- **Asset managers:** news and filings sentiment feeds.
- **Legal ops:** triaging high-risk clauses in vendor contracts.
- **Any regulated enterprise:** PII scrubbing before analytics or model training.

## Files
`clinical_negation.py`, `financial_sentiment.py`, `legal_clauses.py`, `pii_redaction.py`, `domain_config.yml`, `data/samples.jsonl`.
