"""LDA coherence tuning (Gensim) and NMF topics (scikit-learn)."""
import json
import re
from pathlib import Path

import numpy as np
from gensim import corpora
from gensim.models import CoherenceModel, LdaModel
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = Path(__file__).parent
STOP = set("the a an and or of to in is it for on with my i we you your our after when not this that be are was were has have had can could".split())


def load_tickets():
    return [json.loads(l) for l in (BASE / "data" / "tickets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def tokenize(text):
    return [t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in STOP]


def tune_lda(texts, k_values=(2, 3, 4, 5, 6), passes=15, seed=42):
    tokens = [tokenize(t) for t in texts]
    dictionary = corpora.Dictionary(tokens)
    dictionary.filter_extremes(no_below=2, no_above=0.6)
    bow = [dictionary.doc2bow(t) for t in tokens]
    best = (None, -1.0, None)
    for k in k_values:
        lda = LdaModel(bow, num_topics=k, id2word=dictionary, passes=passes, random_state=seed, alpha="auto", eta="auto")
        c_v = CoherenceModel(model=lda, texts=tokens, dictionary=dictionary, coherence="c_v").get_coherence()
        print(f"LDA k={k} c_v={c_v:.4f}")
        if c_v > best[1]:
            best = (lda, c_v, k)
    return best


def nmf_topics(texts, n_topics=4, top_n=8):
    vec = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.7, sublinear_tf=True)
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=n_topics, init="nndsvd", random_state=42, max_iter=400)
    W = nmf.fit_transform(X)
    vocab = np.array(vec.get_feature_names_out())
    topics = [vocab[np.argsort(-row)[:top_n]].tolist() for row in nmf.components_]
    return topics, W


if __name__ == "__main__":
    texts = [t["text"] for t in load_tickets()]
    lda, score, k = tune_lda(texts)
    print("Best k:", k, "coherence:", round(score, 4))
    for tid, words in lda.show_topics(num_topics=k, num_words=6, formatted=False):
        print("LDA", tid, [w for w, _ in words])
    topics, _ = nmf_topics(texts)
    for i, words in enumerate(topics):
        print("NMF", i, words)
