"""BPE, WordPiece and Unigram-LM subword tokenizers implemented from scratch."""
import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple


def word_freqs(corpus: List[str]) -> Counter:
    return Counter(w for line in corpus for w in line.lower().split())


# ----------------------------------------------------------------- BPE
class BPETokenizer:
    def __init__(self, num_merges: int = 200):
        self.num_merges = num_merges
        self.merges: List[Tuple[str, str]] = []

    @staticmethod
    def _pair_counts(splits: Dict[str, List[str]], freqs: Counter) -> Counter:
        pairs: Counter = Counter()
        for word, symbols in splits.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += freqs[word]
        return pairs

    @staticmethod
    def _merge(symbols: List[str], pair: Tuple[str, str]) -> List[str]:
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return out

    def train(self, corpus: List[str]) -> None:
        freqs = word_freqs(corpus)
        splits = {w: list(w) + ["</w>"] for w in freqs}
        for _ in range(self.num_merges):
            pairs = self._pair_counts(splits, freqs)
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], p))
            self.merges.append(best)
            splits = {w: self._merge(s, best) for w, s in splits.items()}

    def tokenize(self, text: str) -> List[str]:
        tokens: List[str] = []
        for word in text.lower().split():
            symbols = list(word) + ["</w>"]
            for pair in self.merges:
                symbols = self._merge(symbols, pair)
            tokens.extend(symbols)
        return tokens


# ----------------------------------------------------------------- WordPiece
class WordPieceTokenizer:
    """Likelihood-scored merges: score(a,b) = freq(ab) / (freq(a) * freq(b))."""

    def __init__(self, vocab_size: int = 300, unk: str = "[UNK]"):
        self.vocab_size = vocab_size
        self.unk = unk
        self.vocab: set = set()

    def train(self, corpus: List[str]) -> None:
        freqs = word_freqs(corpus)
        splits = {w: [w[0]] + ["##" + c for c in w[1:]] for w in freqs}
        self.vocab = {s for sp in splits.values() for s in sp}
        while len(self.vocab) < self.vocab_size:
            sym_freq: Counter = Counter()
            pair_freq: Counter = Counter()
            for w, sp in splits.items():
                for s in sp:
                    sym_freq[s] += freqs[w]
                for a, b in zip(sp, sp[1:]):
                    pair_freq[(a, b)] += freqs[w]
            if not pair_freq:
                break
            best = max(pair_freq, key=lambda p: (pair_freq[p] / (sym_freq[p[0]] * sym_freq[p[1]]), p))
            merged = best[0] + best[1].replace("##", "", 1)
            self.vocab.add(merged)
            for w, sp in splits.items():
                i = 0
                while i < len(sp) - 1:
                    if (sp[i], sp[i + 1]) == best:
                        sp[i:i + 2] = [merged]
                    else:
                        i += 1

    def tokenize(self, text: str) -> List[str]:
        out: List[str] = []
        for word in text.lower().split():
            pieces, start = [], 0
            while start < len(word):
                end, cur = len(word), None
                while start < end:
                    piece = word[start:end] if start == 0 else "##" + word[start:end]
                    if piece in self.vocab:
                        cur = piece
                        break
                    end -= 1
                if cur is None:
                    pieces = [self.unk]
                    break
                pieces.append(cur)
                start = end
            out.extend(pieces)
        return out


# ----------------------------------------------------------------- Unigram LM
class UnigramTokenizer:
    """Unigram LM with EM re-estimation, Viterbi segmentation and loss-based pruning."""

    def __init__(self, vocab_size: int = 150, max_piece_len: int = 8, em_iters: int = 4):
        self.vocab_size = vocab_size
        self.max_piece_len = max_piece_len
        self.em_iters = em_iters
        self.logp: Dict[str, float] = {}

    def _viterbi(self, word: str) -> List[str]:
        n = len(word)
        best = [-math.inf] * (n + 1)
        back = [0] * (n + 1)
        best[0] = 0.0
        for end in range(1, n + 1):
            for start in range(max(0, end - self.max_piece_len), end):
                piece = word[start:end]
                if piece in self.logp and best[start] + self.logp[piece] > best[end]:
                    best[end] = best[start] + self.logp[piece]
                    back[end] = start
        pieces, end = [], n
        while end > 0:
            pieces.append(word[back[end]:end])
            end = back[end]
        return pieces[::-1]

    def train(self, corpus: List[str]) -> None:
        freqs = word_freqs(corpus)
        counts: Counter = Counter()
        for w, f in freqs.items():
            for i in range(len(w)):
                for j in range(i + 1, min(len(w), i + self.max_piece_len) + 1):
                    counts[w[i:j]] += f
        chars = {c for w in freqs for c in w}
        keep = dict(counts.most_common(self.vocab_size * 4))
        for c in chars:
            keep.setdefault(c, 1)
        total = sum(keep.values())
        self.logp = {p: math.log(c / total) for p, c in keep.items()}
        while True:
            for _ in range(self.em_iters):
                em: Counter = Counter()
                for w, f in freqs.items():
                    for p in self._viterbi(w):
                        em[p] += f
                total = sum(em.values())
                self.logp = {p: math.log(c / total) for p, c in em.items() if c > 0}
                for c in chars:
                    self.logp.setdefault(c, math.log(1e-8))
            if len(self.logp) <= self.vocab_size:
                break
            losses: Dict[str, float] = defaultdict(float)
            usage: Counter = Counter()
            for w, f in freqs.items():
                for p in self._viterbi(w):
                    usage[p] += f
            removable = [p for p in self.logp if len(p) > 1]
            removable.sort(key=lambda p: usage[p] * -self.logp[p])
            drop = max(1, int(0.1 * len(removable)))
            for p in removable[:drop]:
                if len(self.logp) > self.vocab_size:
                    del self.logp[p]

    def tokenize(self, text: str) -> List[str]:
        return [p for w in text.lower().split() for p in self._viterbi(w)]


if __name__ == "__main__":
    import json
    from pathlib import Path

    lines = [json.loads(l)["text"] for l in Path(__file__).with_name("data").joinpath("raw_texts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    bpe, wp, uni = BPETokenizer(150), WordPieceTokenizer(220), UnigramTokenizer(180)
    for model in (bpe, wp, uni):
        model.train(lines)
    sample = "hypertension management unaffordable"
    print("BPE      :", bpe.tokenize(sample))
    print("WordPiece:", wp.tokenize(sample))
    print("Unigram  :", uni.tokenize(sample))
