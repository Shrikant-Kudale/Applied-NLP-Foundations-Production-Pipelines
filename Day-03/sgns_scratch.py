"""Skip-gram with negative sampling (SGNS) in pure NumPy."""
import re
from collections import Counter
from typing import List

import numpy as np


class SkipGramNS:
    def __init__(self, dim=50, window=3, negatives=5, min_count=1, lr=0.025, epochs=30, seed=7):
        self.dim, self.window, self.k, self.min_count = dim, window, negatives, min_count
        self.lr, self.epochs = lr, epochs
        self.rng = np.random.default_rng(seed)

    def _build_vocab(self, sentences: List[List[str]]):
        counts = Counter(w for s in sentences for w in s)
        words = [w for w, c in counts.items() if c >= self.min_count]
        self.w2i = {w: i for i, w in enumerate(words)}
        self.i2w = words
        freq = np.array([counts[w] for w in words], dtype=np.float64) ** 0.75
        self.noise = freq / freq.sum()          # unigram^(3/4) noise distribution
        v = len(words)
        self.W_in = (self.rng.random((v, self.dim)) - 0.5) / self.dim
        self.W_out = np.zeros((v, self.dim))

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

    def fit(self, sentences: List[List[str]]):
        self._build_vocab(sentences)
        pairs = []
        for s in sentences:
            ids = [self.w2i[w] for w in s if w in self.w2i]
            for pos, center in enumerate(ids):
                for ctx in ids[max(0, pos - self.window):pos] + ids[pos + 1:pos + 1 + self.window]:
                    pairs.append((center, ctx))
        for _ in range(self.epochs):
            self.rng.shuffle(pairs)
            for center, ctx in pairs:
                negs = self.rng.choice(len(self.i2w), size=self.k, p=self.noise)
                targets = np.concatenate(([ctx], negs))
                labels = np.zeros(len(targets))
                labels[0] = 1.0
                v_c = self.W_in[center]
                u = self.W_out[targets]
                grad = self._sigmoid(u @ v_c) - labels            # dL/dscore
                self.W_in[center] -= self.lr * (grad @ u)
                self.W_out[targets] -= self.lr * np.outer(grad, v_c)
        return self

    def vector(self, word: str) -> np.ndarray:
        return self.W_in[self.w2i[word]]

    def most_similar(self, word: str, topn: int = 5):
        v = self.vector(word)
        sims = (self.W_in @ v) / (np.linalg.norm(self.W_in, axis=1) * np.linalg.norm(v) + 1e-9)
        return [(self.i2w[i], float(sims[i])) for i in np.argsort(-sims) if self.i2w[i] != word][:topn]


def load_sentences(path: str) -> List[List[str]]:
    import json
    with open(path, encoding="utf-8") as fh:
        return [re.findall(r"[a-z]+", json.loads(l)["text"].lower()) for l in fh if l.strip()]


if __name__ == "__main__":
    from pathlib import Path
    sents = load_sentences(str(Path(__file__).parent / "data" / "corpus.jsonl"))
    model = SkipGramNS(dim=40, epochs=40).fit(sents)
    print(model.most_similar("doctor"))
