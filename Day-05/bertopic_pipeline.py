"""Embedding-based topic discovery: SentenceTransformer -> UMAP -> HDBSCAN -> c-TF-IDF (BERTopic)."""
import json
from pathlib import Path

import yaml
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "topic_config.yml").read_text(encoding="utf-8"))


def build_model() -> BERTopic:
    embedder = SentenceTransformer(CFG["embedding_model"])
    umap_model = UMAP(**CFG["umap"], random_state=42)
    hdbscan_model = HDBSCAN(**CFG["hdbscan"], prediction_data=True)
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    return BERTopic(embedding_model=embedder, umap_model=umap_model, hdbscan_model=hdbscan_model,
                    vectorizer_model=vectorizer, ctfidf_model=ctfidf, calculate_probabilities=False, verbose=False)


def run():
    docs = [json.loads(l)["text"] for l in (BASE / "data" / "tickets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    model = build_model()
    topics, _ = model.fit_transform(docs)
    reduced = model.reduce_outliers(docs, topics, strategy="embeddings")
    model.update_topics(docs, topics=reduced)
    print(model.get_topic_info()[["Topic", "Count", "Name"]].to_string(index=False))
    return model


if __name__ == "__main__":
    run()
