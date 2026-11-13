"""Financial sentiment with FinBERT plus numeric-context guardrails."""
import re
from typing import Dict, List

from transformers import pipeline

NUMERIC_CUES = {
    "positive": re.compile(r"\b(?:beat|exceeded|raised guidance|record|surged|upgrade)\b", re.I),
    "negative": re.compile(r"\b(?:missed|plunged|downgrade|default|probe|write-?down|going concern|layoffs?)\b", re.I),
}


class FinancialSentiment:
    def __init__(self, model: str = "ProsusAI/finbert"):
        self.clf = pipeline("text-classification", model=model, top_k=None, truncation=True, max_length=256)

    def score(self, text: str) -> Dict:
        probs = {d["label"].lower(): d["score"] for d in self.clf(text)[0]}
        net = probs.get("positive", 0.0) - probs.get("negative", 0.0)
        label = max(probs, key=probs.get)
        # Guardrail: strong lexical cue contradicting a low-margin model decision flags for review.
        flag = (label == "neutral" and abs(net) < 0.15 and any(p.search(text) for p in NUMERIC_CUES.values()))
        return {"label": label, "net_score": round(net, 4), "probs": probs, "needs_review": flag}

    def portfolio_signal(self, headlines: List[str], weights: List[float] = None) -> float:
        weights = weights or [1.0] * len(headlines)
        scores = [self.score(h)["net_score"] for h in headlines]
        return sum(w * s for w, s in zip(weights, scores)) / max(sum(weights), 1e-9)


if __name__ == "__main__":
    fs = FinancialSentiment()
    for h in ["Company beat quarterly estimates and raised guidance.", "Regulator opens probe into accounting practices."]:
        print(h, fs.score(h))
