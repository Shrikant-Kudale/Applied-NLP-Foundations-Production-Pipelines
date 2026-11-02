"""Bag-of-Words, sublinear TF-IDF and Okapi BM25 implemented from scratch."""
import math
import re
from collections import Counter
from typing import Dict, List, Tuple

STOPWORDS = {"the", "a", "an", "of", "to", "and", "in", "is", "for", "on", "with", "are", "be", "by", "or", "at", "it"}
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class TfidfScratch:
    def __init__(self, sublinear: bool = True, smooth: bool = True):
        self.sublinear, self.smooth = sublinear, smooth
        self.idf: Dict[str, float] = {}
        self.doc_vecs: List[Dict[str, float]] = []

    def fit(self, docs: List[str]) -> "TfidfScratch":
        n = len(docs)
        df: Counter = Counter()
        tokenized = [tokenize(d) for d in docs]
        for toks in tokenized:
            df.update(set(toks))
        for term, d in df.items():
            self.idf[term] = math.log((1 + n) / (1 + d)) + 1 if self.smooth else math.log(n / d)
        self.doc_vecs = [self._vector(toks) for toks in tokenized]
        return self

    def _vector(self, toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        vec = {t: ((1 + math.log(c)) if self.sublinear else c) * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def query(self, text: str, k: int = 3) -> List[Tuple[int, float]]:
        q = self._vector(tokenize(text))
        scores = [(i, sum(w * d.get(t, 0.0) for t, w in q.items())) for i, d in enumerate(self.doc_vecs)]
        return sorted(scores, key=lambda x: -x[1])[:k]


class BM25Okapi:
    """score(D,Q) = sum_i IDF(q_i) * f(q_i,D)(k1+1) / (f(q_i,D) + k1(1 - b + b|D|/avgdl))."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: List[str]) -> "BM25Okapi":
        self.tokenized = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.tokenized]
        self.avgdl = sum(self.doc_len) / max(len(docs), 1)
        self.tf = [Counter(t) for t in self.tokenized]
        df: Counter = Counter()
        for t in self.tokenized:
            df.update(set(t))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        return self

    def score(self, query: str, idx: int) -> float:
        total, dl = 0.0, self.doc_len[idx]
        for term in tokenize(query):
            f = self.tf[idx].get(term, 0)
            if f:
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                total += self.idf.get(term, 0.0) * f * (self.k1 + 1) / denom
        return total

    def rank(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        return sorted(((i, self.score(query, i)) for i in range(len(self.tokenized))), key=lambda x: -x[1])[:k]


if __name__ == "__main__":
    import json
    from pathlib import Path

    base = Path(__file__).parent / "data"
    docs = [json.loads(l)["text"] for l in (base / "kb_articles.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    queries = [json.loads(l)["query"] for l in (base / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tfidf, bm25 = TfidfScratch().fit(docs), BM25Okapi().fit(docs)
    for q in queries:
        print("Q:", q)
        print("  TF-IDF:", tfidf.query(q))
        print("  BM25  :", bm25.rank(q))
