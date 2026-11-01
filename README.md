# Applied-NLP-Foundations-Production-Pipelines

A 15-day applied NLP sprint (2026-11-01 → 2026-11-15) that walks from raw text hygiene and classical lexical models to
transformer pipelines, domain NLP, low-latency serving and a multilingual enterprise capstone.

## Classical → transformer progression
| Stage | Days | Idea |
|---|---|---|
| Text foundations | 01 | Unicode normalization, BPE / WordPiece / Unigram |
| Lexical & static semantics | 02–03 | TF-IDF, BM25, Word2Vec, GloVe, FastText |
| Linguistic structure | 04, 07 | spaCy POS, dependency parsing, matchers, NER, relations |
| Unsupervised & supervised | 05–06 | LDA / NMF / BERTopic, classification, ABSA |
| Contextual models | 08–11 | Sentence-Transformers, summarization, NMT, extractive QA |
| Information systems | 12–13 | Schema extraction, clinical / legal / financial NLP, PII redaction |
| Production | 14–15 | ONNX, INT8, FastAPI, end-to-end triage platform |

## Hybrid spaCy + Hugging Face pattern
1. **Rules first** (regex, `EntityRuler`, `Matcher`) for closed-form, high-precision fields.
2. **Transformers second** for open-class entities, semantics and generation.
3. **Merge policy:** rules win overlaps; transformer fills gaps; low-confidence cases go to review.
4. **Cheap-before-expensive routing:** baseline (TF-IDF/LR) → distilled model → large model.
5. **Privacy at the edge:** redact PII before any model, index or log.

## Folder index and roadmap
| Day | Date | Folder | Topic |
|---|---|---|---|
| 01 | 2026-11-01 | `Day-01/` | Text normalization & subword tokenization |
| 02 | 2026-11-02 | `Day-02/` | BoW, TF-IDF & BM25 |
| 03 | 2026-11-03 | `Day-03/` | Word2Vec, GloVe & FastText |
| 04 | 2026-11-04 | `Day-04/` | spaCy pipelines & matchers |
| 05 | 2026-11-05 | `Day-05/` | LDA, NMF & BERTopic |
| 06 | 2026-11-06 | `Day-06/` | Classification & ABSA |
| 07 | 2026-11-07 | `Day-07/` | NER & relation extraction |
| 08 | 2026-11-08 | `Day-08/` | Sentence-Transformers & semantic search |
| 09 | 2026-11-09 | `Day-09/` | Summarization pipelines |
| 10 | 2026-11-10 | `Day-10/` | NMT & multilingual NLP |
| 11 | 2026-11-11 | `Day-11/` | Extractive QA |
| 12 | 2026-11-12 | `Day-12/` | Information extraction & schemas |
| 13 | 2026-11-13 | `Day-13/` | Clinical, legal & financial NLP |
| 14 | 2026-11-14 | `Day-14/` | ONNX, quantization & FastAPI |
| 15 | 2026-11-15 | `Day-15/` | Multilingual ticket-triage capstone |

Each day folder holds a `README.md` (linguistic/algorithmic explanation, math, latency vs. accuracy, enterprise use cases),
a `metadata.json`, Python implementations, sample JSONL data and YAML configs.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Backdated commit history
`python backdate_commit_pipeline.py` initialises git (branch `main`), asks for min/max commits per day, and creates commits
dated 2026-11-01 … 2026-11-15 using each day's `metadata.json` messages. Afterwards:
```bash
git remote add origin https://github.com/<your-username>/Applied-NLP-Foundations-Production-Pipelines.git
git push -u origin main
```
