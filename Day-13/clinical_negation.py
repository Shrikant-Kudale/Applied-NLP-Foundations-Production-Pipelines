"""NegEx-style clinical negation and experiencer/temporality detection using dependency scopes."""
import re
from typing import Dict, List

import spacy
from spacy.tokens import Doc, Span

PRE_NEG = {"no", "denies", "denied", "without", "negative", "absent", "free", "ruled", "never"}
POST_NEG = {"absent", "negative", "unlikely", "excluded"}
PSEUDO_NEG = {"no change", "not only", "no increase", "not certain if", "gram negative"}
TERMINATORS = {"but", "however", "although", "except", ";", "."}
FAMILY = {"mother", "father", "sister", "brother", "family", "grandmother", "grandfather"}
HISTORY = {"history", "previous", "prior", "past", "resolved"}

Span.set_extension("is_negated", default=False, force=True)
Span.set_extension("experiencer", default="patient", force=True)
Span.set_extension("temporality", default="current", force=True)


def mark_clinical_context(doc: Doc, window: int = 6) -> List[Dict]:
    out = []
    text_lower = doc.text.lower()
    for ent in doc.ents:
        if ent.label_ not in {"PROBLEM", "DISEASE", "SYMPTOM", "CONDITION"} and not ent._.get("is_clinical", False):
            continue
        sent = ent.sent
        left = [t for t in doc[max(sent.start, ent.start - window):ent.start]]
        right = [t for t in doc[ent.end:min(sent.end, ent.end + window)]]
        negated = False
        for i, t in enumerate(reversed(left)):
            if t.lower_ in TERMINATORS:
                break
            if t.lower_ in PRE_NEG:
                phrase = " ".join(x.lower_ for x in left[len(left) - i - 1:len(left) - i + 1])
                negated = not any(p in phrase for p in PSEUDO_NEG)
                break
        if not negated:
            negated = any(t.lower_ in POST_NEG for t in right[:3])
        # dependency scope: ent governed by a negated head ("denies chest pain")
        head = ent.root.head
        if any(c.dep_ == "neg" for c in head.children) or head.lower_ in {"denies", "denied"}:
            negated = True
        ent._.is_negated = negated
        ent._.experiencer = "family" if any(t.lower_ in FAMILY for t in sent) else "patient"
        ent._.temporality = "historical" if any(t.lower_ in HISTORY for t in sent) else "current"
        out.append({"text": ent.text, "negated": negated, "experiencer": ent._.experiencer, "temporality": ent._.temporality})
    return out


def build_clinical_nlp():
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    terms = ["chest pain", "fever", "cough", "shortness of breath", "diabetes", "hypertension", "pneumonia", "nausea", "headache"]
    ruler.add_patterns([{"label": "CONDITION", "pattern": [{"LOWER": w} for w in t.split()]} for t in terms])
    return nlp


if __name__ == "__main__":
    nlp = build_clinical_nlp()
    for text in ["Patient denies chest pain but reports cough.", "No fever or nausea. Mother has diabetes.",
                 "History of hypertension, now resolved; no change in headache."]:
        print(text, "->", mark_clinical_context(nlp(text)))
