"""Hybrid NER: spaCy EntityRuler (high precision rules) + Hugging Face token classification (recall)."""
from typing import Dict, List

import spacy
import torch
from spacy.tokens import Span
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

RULES = [
    {"label": "TICKER", "pattern": [{"TEXT": {"REGEX": r"^[A-Z]{2,5}$"}}, {"TEXT": "Inc"}], "id": "ticker-inc"},
    {"label": "MONEY_RULE", "pattern": [{"TEXT": {"REGEX": r"^\$\d[\d,.]*$"}}, {"LOWER": {"IN": ["million", "billion", "bn", "mn"]}, "OP": "?"}]},
    {"label": "LAW_REF", "pattern": [{"LOWER": "section"}, {"TEXT": {"REGEX": r"^\d+(\([a-z]\))?$"}}]},
]


def build_spacy(model: str = "en_core_web_sm"):
    nlp = spacy.load(model, disable=["lemmatizer"])
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    ruler.add_patterns(RULES)
    return nlp


class HybridNER:
    def __init__(self, hf_model: str = "dslim/bert-base-NER", device: int = -1):
        self.nlp = build_spacy()
        self.hf = pipeline("token-classification", model=hf_model, aggregation_strategy="simple", device=device)

    def predict(self, text: str) -> List[Dict]:
        doc = self.nlp(text)
        rule_ents = [{"start": e.start_char, "end": e.end_char, "label": e.label_, "text": e.text, "source": "rule"}
                     for e in doc.ents if e.label_ in {"TICKER", "MONEY_RULE", "LAW_REF"}]
        model_ents = [{"start": e["start"], "end": e["end"], "label": e["entity_group"], "text": e["word"],
                       "score": float(e["score"]), "source": "transformer"} for e in self.hf(text) if e["score"] >= 0.80]
        return self.merge(rule_ents, model_ents)

    @staticmethod
    def merge(rules: List[Dict], models: List[Dict]) -> List[Dict]:
        """Rules win on overlap; transformer fills the gaps; ties broken by longer span."""
        merged = list(rules)
        for cand in models:
            overlap = [r for r in merged if not (cand["end"] <= r["start"] or cand["start"] >= r["end"])]
            if not overlap:
                merged.append(cand)
            elif all(o["source"] == "transformer" and (cand["end"] - cand["start"]) > (o["end"] - o["start"]) for o in overlap):
                merged = [m for m in merged if m not in overlap] + [cand]
        return sorted(merged, key=lambda e: e["start"])


def train_token_classifier_skeleton(model_name: str, label_list: List[str]):
    """Returns tokenizer + model configured for BIO fine-tuning (use with Trainer + DataCollatorForTokenClassification)."""
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(label_list), id2label=dict(enumerate(label_list)), label2id={l: i for i, l in enumerate(label_list)})
    return tok, model


if __name__ == "__main__":
    import json
    from pathlib import Path
    engine = HybridNER()
    for line in (Path(__file__).parent / "data" / "ner_samples.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            print(rec["id"], [(e["text"], e["label"], e["source"]) for e in engine.predict(rec["text"])])
