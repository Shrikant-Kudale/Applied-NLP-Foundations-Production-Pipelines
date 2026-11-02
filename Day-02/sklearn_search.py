"""Scikit-learn sparse search pipeline for enterprise knowledge-base retrieval."""
import json
from pathlib import Path

import joblib
import numpy as np
import yaml
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "search_config.yml").read_text(encoding="utf-8"))


class SparseSearchIndex:
    def __init__(self, **vec_kwargs):
        self.vectorizer = TfidfVectorizer(**vec_kwargs)
        self.matrix: sparse.csr_matrix = None
        self.ids = []

    def build(self, records):
        self.ids = [r["id"] for r in records]
        self.matrix = self.vectorizer.fit_transform(r["text"] for r in records).tocsr()
        return self

    def search(self, query: str, k: int = 5):
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()   # rows are L2-normalised -> cosine
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]

    def save(self, path: str):
        joblib.dump({"vec": self.vectorizer, "mat": self.matrix, "ids": self.ids}, path)

    @classmethod
    def load(cls, path: str):
        blob = joblib.load(path)
        obj = cls()
        obj.vectorizer, obj.matrix, obj.ids = blob["vec"], blob["mat"], blob["ids"]
        return obj


def reciprocal_rank_fusion(rankings, k: int = 60):
    """Fuse sparse word-level and char n-gram rankings: score = sum 1 / (k + rank)."""
    fused = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


if __name__ == "__main__":
    records = [json.loads(l) for l in (BASE / "data" / "kb_articles.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    word_idx = SparseSearchIndex(**CFG["word_vectorizer"]).build(records)
    char_idx = SparseSearchIndex(**CFG["char_vectorizer"]).build(records)
    for q in [json.loads(l)["query"] for l in (BASE / "data" / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]:
        print(q, "->", reciprocal_rank_fusion([word_idx.search(q, 5), char_idx.search(q, 5)])[:3])
