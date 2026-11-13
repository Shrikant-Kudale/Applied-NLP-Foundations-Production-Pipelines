"""Legal obligation / risk clause tagging with deontic cues and a TF-IDF risk classifier."""
import re
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DEONTIC = {
    "obligation": re.compile(r"\b(shall|must|is required to|agrees to|undertakes to)\b", re.I),
    "prohibition": re.compile(r"\b(shall not|must not|may not|is prohibited from)\b", re.I),
    "permission": re.compile(r"\b(may|is entitled to|is permitted to)\b", re.I),
    "condition": re.compile(r"\b(provided that|subject to|unless|in the event that|if)\b", re.I),
}
CLAUSE_CUES = {
    "indemnification": r"\bindemnif", "limitation_of_liability": r"limit(?:ation)? of liability|shall not exceed",
    "termination": r"\bterminat", "confidentiality": r"confidential", "governing_law": r"governed by|governing law",
    "force_majeure": r"force majeure", "auto_renewal": r"automatically renew|auto-?renew",
}
RISK_TRAIN = [
    ("Supplier shall indemnify the Client against all losses without limit.", "high"),
    ("Liability is unlimited and survives termination of this Agreement.", "high"),
    ("This Agreement renews automatically unless cancelled ninety days prior.", "medium"),
    ("Either party may terminate on thirty days written notice.", "low"),
    ("Total liability shall not exceed fees paid in the preceding twelve months.", "low"),
    ("Client waives all rights to claim consequential damages and any refund.", "high"),
    ("Notices shall be sent to the addresses set out in Schedule A.", "low"),
]


def tag_clause(text: str) -> Dict:
    deontic = [k for k, p in DEONTIC.items() if p.search(text)]
    if "prohibition" in deontic and "obligation" in deontic:
        deontic.remove("obligation")      # 'shall not' matches 'shall'
    types = [k for k, p in CLAUSE_CUES.items() if re.search(p, text, re.I)]
    return {"deontic": deontic, "clause_types": types}


def train_risk_model():
    X, y = zip(*RISK_TRAIN)
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=500, class_weight="balanced")).fit(X, y)


def analyse_contract(text: str, risk_model=None) -> List[Dict]:
    risk_model = risk_model or train_risk_model()
    results = []
    for sent in re.split(r"(?<=[.;])\s+", text):
        if len(sent.split()) < 4:
            continue
        tags = tag_clause(sent)
        if tags["deontic"] or tags["clause_types"]:
            results.append({"sentence": sent, **tags, "risk": risk_model.predict([sent])[0]})
    return results


if __name__ == "__main__":
    sample = ("The Supplier shall indemnify the Client for all losses. The Client shall not disclose confidential information. "
              "This Agreement renews automatically unless terminated with 60 days notice.")
    for row in analyse_contract(sample):
        print(row)
