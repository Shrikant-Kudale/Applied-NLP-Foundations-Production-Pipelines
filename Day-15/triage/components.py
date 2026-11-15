"""Component layer: language detection, PII redaction, hybrid NER, ABSA, topics, duplicate retrieval."""
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
from transformers import pipeline

SCRIPTS = {"hi": (0x0900, 0x097F), "bn": (0x0980, 0x09FF), "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F),
           "ar": (0x0600, 0x06FF), "ru": (0x0400, 0x04FF)}
HINGLISH = {"hai", "nahi", "kya", "mera", "aap", "mujhe", "paisa", "wapas", "karo", "hua"}
PII_RE = {"EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "PHONE": re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)"),
          "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"), "ORDER": re.compile(r"\b(?:order|ord)[\s#:]*([A-Z]?\d{5,10})\b", re.I)}
ASPECTS = {"billing": ["charge", "invoice", "refund", "payment", "billed"], "delivery": ["delivery", "shipping", "parcel", "arrived", "courier"],
           "account": ["login", "password", "account", "sign in"], "product": ["crash", "broken", "damaged", "quality", "app"],
           "support": ["support", "agent", "reply", "helpdesk"]}


def detect_language(text: str) -> str:
    counts: Counter = Counter()
    for ch in text:
        cp = ord(ch)
        for lang, (lo, hi) in SCRIPTS.items():
            if lo <= cp <= hi:
                counts[lang] += 1
    if counts:
        return counts.most_common(1)[0][0]
    toks = re.findall(r"[a-z]+", text.lower())
    if toks and sum(t in HINGLISH for t in toks) / len(toks) >= 0.2:
        return "hi-Latn"
    return "en"


def redact_pii(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for label, pat in PII_RE.items():
        text = pat.sub(f"[{label}]", text)
    return text


class HybridNER:
    def __init__(self, hf_model: str = "dslim/bert-base-NER"):
        self.nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        ruler = self.nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
        ruler.add_patterns([{"label": "PRODUCT_SKU", "pattern": [{"TEXT": {"REGEX": r"^[A-Z]{3}-\d{3,5}$"}}]}])
        self.hf = pipeline("token-classification", model=hf_model, aggregation_strategy="simple")

    def extract(self, text: str) -> List[Dict]:
        rules = [{"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char, "source": "rule"}
                 for e in self.nlp(text).ents if e.label_ == "PRODUCT_SKU"]
        model = [{"text": e["word"], "label": e["entity_group"], "start": e["start"], "end": e["end"], "source": "transformer"}
                 for e in self.hf(text) if e["score"] >= 0.85]
        merged = list(rules)
        for m in model:
            if all(m["end"] <= r["start"] or m["start"] >= r["end"] for r in merged):
                merged.append(m)
        return sorted(merged, key=lambda e: e["start"])


class ABSA:
    def __init__(self, model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"):
        self.clf = pipeline("text-classification", model=model, top_k=None, truncation=True)

    def score(self, text: str) -> Dict[str, float]:
        out: Dict[str, List[float]] = {}
        for clause in re.split(r"[.;!?]|\bbut\b|\bhowever\b", text, flags=re.I):
            clause = clause.strip()
            if not clause:
                continue
            aspects = [a for a, kws in ASPECTS.items() if any(k in clause.lower() for k in kws)]
            if not aspects:
                continue
            probs = {d["label"].lower(): d["score"] for d in self.clf(clause)[0]}
            net = probs.get("positive", 0.0) - probs.get("negative", 0.0)
            for a in aspects:
                out.setdefault(a, []).append(net)
        return {a: round(float(np.mean(v)), 4) for a, v in out.items()}


class DuplicateIndex:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", threshold: float = 0.85):
        self.encoder = SentenceTransformer(model)
        self.threshold = threshold
        self.ids: List[str] = []
        self.emb: Optional[np.ndarray] = None

    def add(self, ticket_id: str, text: str):
        vec = self.encoder.encode([text], normalize_embeddings=True)
        self.emb = vec if self.emb is None else np.vstack([self.emb, vec])
        self.ids.append(ticket_id)

    def find(self, text: str, k: int = 3) -> List[Dict]:
        if self.emb is None:
            return []
        q = self.encoder.encode([text], normalize_embeddings=True)
        sims = (self.emb @ q.T).ravel()
        order = np.argsort(-sims)[:k]
        return [{"ticket_id": self.ids[i], "similarity": round(float(sims[i]), 4), "is_duplicate": bool(sims[i] >= self.threshold)} for i in order]


class TopicTrends:
    """Incremental BERTopic wrapper: fit on a window of tickets, report top topics."""

    def __init__(self, min_cluster_size: int = 3):
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from umap import UMAP
        self.model = BERTopic(embedding_model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"),
                              umap_model=UMAP(n_neighbors=5, n_components=5, min_dist=0.0, metric="cosine", random_state=42),
                              hdbscan_model=HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1, prediction_data=True), verbose=False)

    def fit_report(self, texts: List[str]) -> List[Dict]:
        self.model.fit(texts)
        info = self.model.get_topic_info()
        return [{"topic": int(r.Topic), "count": int(r.Count), "name": r.Name} for r in info.itertuples() if r.Topic != -1]
