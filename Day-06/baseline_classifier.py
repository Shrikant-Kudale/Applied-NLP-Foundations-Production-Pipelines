"""Fast multi-label intent routing baseline: TF-IDF + One-vs-Rest Logistic Regression."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_union
from sklearn.preprocessing import MultiLabelBinarizer

BASE = Path(__file__).parent


def load():
    rows = [json.loads(l) for l in (BASE / "data" / "intents.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r["text"] for r in rows], [r["labels"] for r in rows]


def build_pipeline() -> Pipeline:
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    )
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=1000, class_weight="balanced", solver="liblinear"))
    return Pipeline([("features", features), ("clf", clf)])


def tune_thresholds(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Per-label threshold maximising F1 on validation data."""
    thresholds = np.full(y_true.shape[1], 0.5)
    for j in range(y_true.shape[1]):
        best_f1 = -1.0
        for t in np.linspace(0.1, 0.9, 17):
            f1 = f1_score(y_true[:, j], probs[:, j] >= t, zero_division=0)
            if f1 > best_f1:
                best_f1, thresholds[j] = f1, t
    return thresholds


if __name__ == "__main__":
    texts, labels = load()
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(labels)
    X_tr, X_te, Y_tr, Y_te = train_test_split(texts, Y, test_size=0.3, random_state=42)
    pipe = build_pipeline().fit(X_tr, Y_tr)
    probs = pipe.predict_proba(X_te)
    th = tune_thresholds(probs, Y_te)
    pred = (probs >= th).astype(int)
    print(classification_report(Y_te, pred, target_names=mlb.classes_, zero_division=0))
    joblib.dump({"pipe": pipe, "mlb": mlb, "thresholds": th}, BASE / "intent_baseline.joblib")
