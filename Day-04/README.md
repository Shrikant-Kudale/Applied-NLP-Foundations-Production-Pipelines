# Day 04 — spaCy Linguistic Pipelines: POS, Dependency Parsing & Rule Matchers (2026-11-04)

## Linguistic & algorithmic explanation
spaCy chains tokenizer → tagger → dependency parser → NER. Each component writes annotations on a shared `Doc`.
Contracts and invoices are formulaic, so deterministic rules over linguistic annotations beat statistical models on precision and cost.
- `Matcher` works over token attributes (`LOWER`, `POS`, `ENT_TYPE`, `REGEX`, operators `?`, `+`, `{n,m}`).
- `DependencyMatcher` matches subtrees: `shall` (aux) → head verb → `nsubj` yields "who is obliged"; `pay` → `dobj` yields "what is owed".
- Custom components (`@Language.factory`) add domain steps such as merging `Section 4(b)` into one token so the parser sees a single node.

## Mathematical foundations
- Transition-based dependency parsing selects `a* = argmax_a score(s, a)` over {SHIFT, LEFT-ARC, RIGHT-ARC} with a neural scorer; complexity is `O(n)`.
- Rule precision/recall: `P = TP/(TP+FP)`, `R = TP/(TP+FN)`; rules typically trade recall for precision, then a model covers the long tail.

## Production latency vs. accuracy trade-offs
| Component | Throughput (CPU core) | Notes |
|---|---|---|
| Tokenizer + tagger (sm) | ~10k words/s | Cython, no GPU |
| + parser | ~7k words/s | Required for DependencyMatcher |
| Matcher / PhraseMatcher | negligible | Linear in tokens |
| `en_core_web_trf` | ~600 words/s CPU | +3–4 F1 on NER, 10× cost |
Disable unused components and use `nlp.pipe(..., batch_size=64)`.

## Real-world enterprise use cases
- **Contract analytics:** payment terms, termination notice, governing law, liability caps.
- **Accounts payable:** total, due date and vendor extraction from invoice text.
- **Audit:** obligation extraction (who must do what) for compliance matrices.

## Files
`spacy_clause_pipeline.py`, `clause_patterns.json`, `pipeline_config.yml`, `data/contracts.jsonl`.
