# Day 10 — Neural Machine Translation & Multilingual NLP, Indic & Global (2026-11-10)

## Linguistic & algorithmic explanation
Multilingual pipelines start with **language identification**: Unicode script ranges separate Devanagari, Tamil, Arabic or Cyrillic text instantly, while Latin-script text needs statistical identification (fastText `lid.176`) and heuristics for **romanized Hindi/Hinglish** such as "mera paisa wapas nahi hua".
Indic text needs normalisation (NFC, nukta forms, zero-width joiners) before tokenisation. **NMT** models (NLLB-200, IndicTrans2) use encoder-decoder Transformers with language tags; **XLM-RoBERTa** provides a shared cross-lingual representation space enabling zero-shot transfer of classifiers trained in one language.

## Mathematical foundations
- Autoregressive decoding: `p(y|x) = Π_t p(y_t | y_<t, x)`; beam search keeps the top-`B` partial hypotheses.
- BLEU: `BP · exp(Σ_(n=1..4) (1/4) log p_n)`, `BP = min(1, e^(1−r/c))`.
- chrF++: `F_β = (1+β²) · chrP · chrR / (β² · chrP + chrR)` with β = 2 over character n-grams (1–6) plus word n-grams (1–2); more stable than BLEU for morphologically rich languages.
- Cross-lingual alignment: `cos(f(x_src), f(x_tgt))` for parallel sentences should exceed non-parallel baselines.

## Production latency vs. accuracy trade-offs
| Choice | Latency | Quality |
|---|---|---|
| Script-based LID | microseconds | Perfect for non-Latin scripts only |
| fastText LID | ~0.1 ms | Strong; weak on very short or code-mixed text |
| NLLB-600M distilled | 0.3–1 s per sentence on CPU | Good across 200 languages |
| IndicTrans2 200M distilled | similar | Best on Indian languages |
| Translate-then-classify vs. multilingual classifier | extra MT hop vs. single pass | MT hop adds cost but lets one English model serve all languages |

## Real-world enterprise use cases
- **Global support triage:** detect, translate and route tickets from Hindi, Marathi, Tamil, Arabic and Russian customers.
- **Regulatory monitoring** across multilingual news and gazettes.
- **Code-mixed social listening** for Indian consumer brands.

## Files
`langid_translit.py`, `nmt_pipeline.py`, `mt_eval.py`, `nmt_config.yml`, `data/multilingual.jsonl`, `data/mt_eval.jsonl`.
