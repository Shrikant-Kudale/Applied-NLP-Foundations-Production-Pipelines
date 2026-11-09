"""TextRank extractive summarization (graph centrality over sentence similarity)."""
import re
from typing import List

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return [p.strip() for p in parts if len(p.split()) >= 4]


def textrank_summary(text: str, num_sentences: int = 3, damping: float = 0.85) -> str:
    sents = split_sentences(text)
    if len(sents) <= num_sentences:
        return " ".join(sents)
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(sents)
    sim = cosine_similarity(tfidf)
    for i in range(len(sents)):
        sim[i, i] = 0.0
    graph = nx.from_numpy_array(sim)
    scores = nx.pagerank(graph, alpha=damping, max_iter=200)
    top = sorted(sorted(scores, key=scores.get, reverse=True)[:num_sentences])  # keep original order
    return " ".join(sents[i] for i in top)


if __name__ == "__main__":
    import json
    from pathlib import Path
    doc = json.loads((Path(__file__).parent / "data" / "articles.jsonl").read_text(encoding="utf-8").splitlines()[0])
    print(textrank_summary(doc["text"], 3))
