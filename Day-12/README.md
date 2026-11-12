# Day 12 — Information Extraction & Structured Schema Parsing (2026-11-12)

## Linguistic & algorithmic explanation
Information extraction converts messy emails and PDF text into validated records. The layered approach:
1. **Regex & entity rulers** for closed formats (invoice numbers, order IDs, emails, currency amounts).
2. **spaCy NER + dependency context** for open entities (vendor, dates) and context-sensitive roles ("due on" → due date).
3. **Coreference heuristics:** replace "it/they" with the nearest preceding organisation within two sentences, so facts about "the company" attach to the right entity.
4. **Zero-/few-shot transformers** (NLI zero-shot, or an LLM given the JSON schema) for intent and fields without labelled data.
5. **Pydantic validation** guarantees a strict schema; failures are returned with errors and routed to review instead of silently ingested.

## Mathematical foundations
- Zero-shot via NLI: `P(label | text) = softmax_l( entail_logit(text, "This is about {l}") )`.
- Extraction quality: field-level `F1`, plus *exact-record accuracy* `= records fully correct / total`.
- Confidence gating: auto-accept if `min_field_confidence ≥ θ`, else human review; expected cost `= p_err · C_err + (1−p_auto) · C_review`.

## Production latency vs. accuracy trade-offs
| Layer | Latency | Precision | Recall |
|---|---|---|---|
| Regex/rules | < 1 ms | Very high | Format-bound |
| spaCy NER | ~5 ms | High | Medium |
| Zero-shot BART-MNLI | 200–400 ms per label set | Medium | High flexibility |
| LLM few-shot | 1–3 s | High with schema | High |
Run cheap layers first and call heavy models only for unresolved fields.

## Real-world enterprise use cases
- **Accounts payable automation:** invoice header and total extraction.
- **Customer-email intake:** intent, order IDs, urgency and deadline to populate CRM fields.
- **Compliance filings:** normalising dates and amounts into audited schemas.

## Files
`schemas.py`, `extractor.py`, `extraction_config.yml`, `data/documents.jsonl`.
