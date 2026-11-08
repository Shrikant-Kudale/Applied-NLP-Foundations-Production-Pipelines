"""Bi-encoder retrieval, cross-encoder re-ranking and Matryoshka (MRL) dimension truncation."""
import json
from pathlib import Path
from typing import List

import numpy as np
import yaml
from sentence_transformers import CrossEncoder, SentenceTransformer

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "search_config.yml").read_text(encoding="utf-8"))


def truncate_and_normalize(emb: np.ndarray, dim: int) -> np.ndarray:
    """MRL embeddings pack information into leading dimensions: slice then re-normalise."""
    cut = emb[:, :dim]
    return cut / np.linalg.norm(cut, axis=1, keepdims=True).clip(min=1e-12)


class SemanticSearch:
    def __init__(self):
        self.bi = SentenceTransformer(CFG["bi_encoder"])
        self.cross = CrossEncoder(CFG["cross_encoder"])
        self.docs: List[dict] = []
        self.emb: np.ndarray = None

    def index(self, docs: List[dict], dim: int = None):
        self.docs = docs
        full = self.bi.encode([d["text"] for d in docs], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        self.emb = truncate_and_normalize(full, dim) if dim else full
        self.dim = self.emb.shape[1]

    def retrieve(self, query: str, k: int = 10):
        q = self.bi.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        q = truncate_and_normalize(q, self.dim)
        scores = (self.emb @ q.T).ravel()            # cosine == dot product on unit vectors
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def search(self, query: str, k: int = 3, candidates: int = 10):
        cand = self.retrieve(query, candidates)
        pairs = [(query, self.docs[i]["text"]) for i, _ in cand]
        rerank = self.cross.predict(pairs, batch_size=32)
        order = np.argsort(-rerank)[:k]
        return [{"id": self.docs[cand[j][0]]["id"], "text": self.docs[cand[j][0]]["text"],
                 "bi_score": cand[j][1], "cross_score": float(rerank[j])} for j in order]


def recall_at_k(ranked_ids: List[str], relevant: set, k: int) -> float:
    return len(set(ranked_ids[:k]) & relevant) / max(len(relevant), 1)


if __name__ == "__main__":
    docs = [json.loads(l) for l in (BASE / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    engine = SemanticSearch()
    for dim in (None, 256, 128, 64):
        engine.index(docs, dim)
        res = engine.search("how do I get my money back for a double charge", k=2)
        print(f"dim={engine.dim}:", [(r['id'], round(r['cross_score'], 3)) for r in res])
