# Day 07 — Named Entity Recognition & Relation Extraction (2026-11-07)

## Linguistic & algorithmic explanation
NER is sequence labelling: assign every token a tag from a scheme. **BIO** marks Begin/Inside/Outside; **BILOU** adds Last and Unit tags, which gives the model explicit boundary signals and typically +0.5–1 F1.
With subword tokenizers, labels are aligned to the first sub-token (`-100` masks the rest) so each word is scored once.
A **hybrid** system lets a rule layer (`EntityRuler`) own high-precision, closed-form entities (tickers, statute references, money formats) while a transformer supplies open-class entities (people, organisations, places).
**Relation extraction** with a dependency parse reads `(subject, predicate, object)` off verb arguments, handling passives, negation, prepositional objects and conjoined verbs.

## Mathematical foundations
- Softmax token classifier: `p(y_i|x) = softmax(W h_i + b)`, loss `−Σ_i log p(y_i*|x)`; CRF layers add a transition matrix `A`: `score(y) = Σ_i (E_(i,y_i) + A_(y_(i−1),y_i))`, decoded with Viterbi.
- Entity-level metrics (seqeval): `P = correct_spans / predicted_spans`, `R = correct_spans / gold_spans`, `F1 = 2PR/(P+R)`.
- Span merge policy: rule span wins on overlap; otherwise keep the longer transformer span.

## Production latency vs. accuracy trade-offs
| Stack | Latency (CPU, 100 tokens) | Strength |
|---|---|---|
| spaCy rules only | < 1 ms | Perfect precision on templates |
| spaCy `sm` NER | ~3 ms | Good baseline |
| BERT-base NER | ~40–80 ms | Higher recall on novel names |
| Hybrid (rules → transformer) | ~45–85 ms | Best precision/recall; rules guard critical fields |
Batch sentences, truncate at 256 tokens, and cache repeated documents.

## Real-world enterprise use cases
- **Financial news analytics:** company–event–amount triplets for alerts.
- **KYC / AML:** screening names, organisations and jurisdictions in onboarding documents.
- **Healthcare:** linking clinicians, institutions and trials in research feeds.

## Files
`bio_schemes.py`, `hybrid_ner.py`, `relation_extraction.py`, `ner_config.yml`, `data/ner_samples.jsonl`.
