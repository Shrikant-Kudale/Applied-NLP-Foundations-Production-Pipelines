"""Semantic deduplication (cosine threshold + union-find) and agglomerative clustering."""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.cluster import AgglomerativeClustering

BASE = Path(__file__).parent


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def semantic_dedup(texts: List[str], model: SentenceTransformer, threshold: float = 0.88) -> Dict[int, List[int]]:
    emb = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    hits = util.paraphrase_mining_embeddings(emb, top_k=5, score_function=util.dot_score)
    uf = UnionFind(len(texts))
    for score, i, j in hits:
        if score >= threshold:
            uf.union(i, j)
    groups: Dict[int, List[int]] = {}
    for i in range(len(texts)):
        groups.setdefault(uf.find(i), []).append(i)
    return groups


def cluster(texts: List[str], model: SentenceTransformer, distance_threshold: float = 0.6):
    emb = model.encode(texts, normalize_embeddings=True)
    algo = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=distance_threshold)
    return algo.fit_predict(emb)


if __name__ == "__main__":
    rows = [json.loads(l) for l in (BASE / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [r["text"] for r in rows]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    for root, members in semantic_dedup(texts, model).items():
        if len(members) > 1:
            print("DUPLICATE GROUP:", [rows[i]["id"] for i in members])
    print("clusters:", cluster(texts, model).tolist())
