# Day 01 — Text Normalization, Unicode Hygiene & Subword Tokenization (2026-11-01)

## Linguistic & algorithmic explanation
Raw enterprise text is noisy: ligatures (`ﬁnance`), full-width forms (`ＡＰＩ`), zero-width joiners, non-breaking spaces and
typographic quotes all fragment vocabularies. **NFKC** (compatibility decomposition followed by canonical composition) folds these
variants into canonical code points. The danger is over-cleaning: `5 mg/dL`, `$4.2bn`, `≥ 10 mg`, `E11.9` and `NSE:INFY` carry
semantic payload, so `normalize.py` shields them with placeholder slots before whitespace and punctuation passes, then restores them.

Subword tokenizers bound vocabulary size while remaining open-vocabulary:
- **BPE** starts from characters and greedily merges the most frequent adjacent pair; encoding replays the merge list in order.
- **WordPiece** merges by likelihood gain, `score(a,b) = count(ab) / (count(a) · count(b))`, and encodes with greedy longest-match-first using `##` continuation pieces.
- **Unigram LM** keeps a large seed vocabulary with piece probabilities `p(x)`; a word is segmented by Viterbi to maximise `Σ log p(x_i)`, EM re-estimates `p`, and pieces with the smallest corpus-likelihood loss are pruned.

## Mathematical foundations
- BPE merge: `(a*, b*) = argmax_(a,b) count(a,b)`.
- Unigram objective: `L = Σ_w freq(w) · log Σ_(x ∈ S(w)) Π_i p(x_i)`, approximated with the Viterbi path.
- Diagnostics: **fertility** = tokens / words; **compression ratio** = characters / tokens; **OOV rate** should be 0 for byte-level BPE.

## Production latency vs. accuracy trade-offs
| Choice | Latency | Accuracy impact |
|---|---|---|
| Larger vocab | Shorter sequences, cheaper attention | Bigger embedding matrix, rarer tokens under-trained |
| Byte-level BPE | No `[UNK]` | Longer sequences for non-Latin scripts |
| Unigram sampling | Training-time only | Subword regularisation improves robustness |
| Rust `tokenizers` | ~1M tokens/s per core | Identical output to Python reference |

## Real-world enterprise use cases
- **Clinical NLP:** keeping dosage units and ICD-10 codes intact so downstream NER and coding models see them.
- **Financial filings:** preserving currency amounts and tickers while normalising PDF-extracted ligatures.
- **Support platforms:** retraining a domain tokenizer so product names stop shattering into 6+ pieces.

## Files
`normalize.py`, `subword_scratch.py`, `hf_tokenizers_train.py`, `tokenizer_config.yml`, `data/raw_texts.jsonl`.
