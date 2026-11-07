"""Dependency-based (Subject, Predicate, Object) triplet extraction from news and filings."""
from typing import List, Tuple

import spacy
from spacy.tokens import Token

SUBJ = {"nsubj", "nsubjpass"}
OBJ = {"dobj", "obj", "attr", "dative", "pobj"}


def expand(token: Token) -> str:
    """Return the token with compounds, modifiers and appositions (the noun chunk head span)."""
    left = [c for c in token.lefts if c.dep_ in {"compound", "amod", "nummod", "poss", "det"} and c.dep_ != "det"]
    right = [c for c in token.rights if c.dep_ in {"flat", "appos"}]
    words = sorted(left + [token] + right, key=lambda t: t.i)
    return " ".join(t.text for t in words)


def extract_triplets(doc) -> List[Tuple[str, str, str]]:
    triplets = []
    for token in doc:
        if token.pos_ != "VERB":
            continue
        subjects = [c for c in token.children if c.dep_ in SUBJ]
        objects = [c for c in token.children if c.dep_ in OBJ]
        for prep in (c for c in token.children if c.dep_ == "prep"):
            objects.extend(c for c in prep.children if c.dep_ == "pobj")
        # conjoined verbs inherit the subject: "X acquired Y and renamed Z"
        if not subjects and token.dep_ == "conj" and token.head.pos_ == "VERB":
            subjects = [c for c in token.head.children if c.dep_ in SUBJ]
        neg = any(c.dep_ == "neg" for c in token.children)
        predicate = ("not " if neg else "") + token.lemma_
        for s in subjects:
            for o in objects:
                triplets.append((expand(s), predicate, expand(o)))
    return triplets


def entity_linked(doc, triplets):
    """Keep triplets whose subject or object overlaps a named entity (reduces noise on general text)."""
    ent_texts = {e.text for e in doc.ents}
    return [t for t in triplets if any(e in t[0] or e in t[2] for e in ent_texts)]


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")
    text = ("Microsoft acquired Activision Blizzard for $68.7 billion. Regulators did not block the deal, "
            "and Sony filed a complaint with the FTC.")
    d = nlp(text)
    for triple in entity_linked(d, extract_triplets(d)):
        print(triple)
