"""Aspect-Based Sentiment Analysis: lexicon aspect extraction + sentence-pair transformer polarity."""
import json
import re
from pathlib import Path
from typing import Dict, List

import yaml
from transformers import pipeline

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "classifier_config.yml").read_text(encoding="utf-8"))
ASPECTS: Dict[str, List[str]] = CFG["aspects"]


def split_clauses(text: str) -> List[str]:
    return [c.strip() for c in re.split(r"[.;!?]|\bbut\b|\bhowever\b|\bwhile\b", text, flags=re.I) if c.strip()]


def extract_aspects(clause: str) -> List[str]:
    lowered = clause.lower()
    return [a for a, kws in ASPECTS.items() if any(re.search(rf"\b{re.escape(k)}", lowered) for k in kws)]


class ABSAEngine:
    def __init__(self):
        self.clf = pipeline("text-classification", model=CFG["absa_model"], top_k=None, truncation=True)

    def analyse(self, review: str) -> List[dict]:
        out = []
        for clause in split_clauses(review):
            for aspect in extract_aspects(clause):
                # Aspect-conditioned input: "<clause> [SEP] <aspect>" lets the model focus on the target.
                scores = {s["label"].lower(): s["score"] for s in self.clf(f"{clause} [SEP] {aspect}")[0]}
                polarity = max(scores, key=scores.get)
                out.append({"aspect": aspect, "clause": clause, "polarity": polarity, "confidence": round(scores[polarity], 4)})
        return out


def aggregate(results: List[dict]) -> Dict[str, float]:
    """Net sentiment per aspect in [-1, 1] = (pos - neg) / total."""
    agg: Dict[str, List[int]] = {}
    for r in results:
        agg.setdefault(r["aspect"], []).append({"positive": 1, "negative": -1}.get(r["polarity"], 0))
    return {a: sum(v) / len(v) for a, v in agg.items()}


if __name__ == "__main__":
    engine = ABSAEngine()
    for line in (BASE / "data" / "reviews.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            res = engine.analyse(rec["text"])
            print(rec["id"], aggregate(res))
