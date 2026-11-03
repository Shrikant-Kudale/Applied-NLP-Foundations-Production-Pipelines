"""Gensim Word2Vec / FastText pipelines and character n-gram OOV recovery."""
import json
import re
from pathlib import Path
from typing import List

import numpy as np
import yaml
from gensim.models import FastText, Word2Vec

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "embedding_config.yml").read_text(encoding="utf-8"))


def load_sentences() -> List[List[str]]:
    with (BASE / "data" / "corpus.jsonl").open(encoding="utf-8") as fh:
        return [re.findall(r"[a-z]+", json.loads(l)["text"].lower()) for l in fh if l.strip()]


def char_ngrams(word: str, n_min: int = 3, n_max: int = 6) -> List[str]:
    wrapped = f"<{word}>"
    return [wrapped[i:i + n] for n in range(n_min, n_max + 1) for i in range(len(wrapped) - n + 1)]


def oov_vector(model: FastText, word: str) -> np.ndarray:
    """FastText OOV vector = mean of in-vocabulary n-gram vectors (what gensim does internally)."""
    grams = [g for g in char_ngrams(word, model.wv.min_n, model.wv.max_n)]
    return model.wv[word] if grams else np.zeros(model.vector_size)


def train_models():
    sents = load_sentences()
    w2v = Word2Vec(sentences=sents, sg=1, negative=CFG["negative"], **CFG["common"])
    ft = FastText(sentences=sents, sg=1, negative=CFG["negative"], min_n=CFG["fasttext"]["min_n"],
                  max_n=CFG["fasttext"]["max_n"], **CFG["common"])
    return w2v, ft


if __name__ == "__main__":
    w2v, ft = train_models()
    for typo in ["medicne", "treatmnet", "hospitalisation"]:
        in_vocab = typo in w2v.wv.key_to_index
        print(f"{typo}: word2vec_has_vector={in_vocab}; fasttext_neighbours={ft.wv.most_similar(typo, topn=3)}")
    print("analogy-style query:", ft.wv.most_similar(positive=["doctor", "hospital"], negative=["nurse"], topn=3))
    w2v.save(str(BASE / "w2v.model"))
    ft.save(str(BASE / "fasttext.model"))
