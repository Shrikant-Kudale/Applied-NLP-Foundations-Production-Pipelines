"""Orchestrates the full triage flow for one ticket and for batches."""
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .components import ABSA, DuplicateIndex, HybridNER, TopicTrends, detect_language, redact_pii

BASE = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((BASE / "triage_config.yml").read_text(encoding="utf-8"))


class TriageEngine:
    def __init__(self, translator=None):
        self.ner = HybridNER(CFG["ner_model"])
        self.absa = ABSA(CFG["absa_model"])
        self.dups = DuplicateIndex(CFG["embedding_model"], CFG["duplicate_threshold"])
        self.translator = translator          # optional Day-10 NLLBTranslator for non-English tickets

    def _to_english(self, text: str, lang: str) -> str:
        if lang in ("en", "hi-Latn") or self.translator is None:
            return text
        return self.translator.translate([text], src=lang, tgt="en")[0]

    @staticmethod
    def _priority(sentiment: Dict[str, float], duplicates: List[Dict], text: str) -> str:
        worst = min(sentiment.values(), default=0.0)
        urgent = any(w in text.lower() for w in ("urgent", "immediately", "legal", "chargeback", "fraud"))
        if urgent or worst <= CFG["priority"]["high_sentiment"]:
            return "high"
        if any(d["is_duplicate"] for d in duplicates) or worst <= CFG["priority"]["medium_sentiment"]:
            return "medium"
        return "low"

    @staticmethod
    def _route(sentiment: Dict[str, float]) -> str:
        if not sentiment:
            return CFG["default_queue"]
        aspect = min(sentiment, key=sentiment.get)
        return CFG["queues"].get(aspect, CFG["default_queue"])

    def process(self, ticket_id: str, text: str, register: bool = True) -> Dict:
        lang = detect_language(text)
        redacted = redact_pii(text)                    # PII removed BEFORE any model or index sees the text
        english = self._to_english(redacted, lang)
        entities = self.ner.extract(english)
        sentiment = self.absa.score(english)
        duplicates = self.dups.find(english)
        result = {"ticket_id": ticket_id, "language": lang, "redacted_text": redacted, "english_text": english,
                  "entities": entities, "aspect_sentiment": sentiment, "duplicates": duplicates,
                  "priority": self._priority(sentiment, duplicates, english), "queue": self._route(sentiment)}
        if register:
            self.dups.add(ticket_id, english)
        return result

    def process_batch(self, tickets: List[Dict]) -> List[Dict]:
        return [self.process(t["ticket_id"], t["text"]) for t in tickets]

    @staticmethod
    def trend_report(english_texts: List[str]) -> List[Dict]:
        return TopicTrends(CFG["topics"]["min_cluster_size"]).fit_report(english_texts)
