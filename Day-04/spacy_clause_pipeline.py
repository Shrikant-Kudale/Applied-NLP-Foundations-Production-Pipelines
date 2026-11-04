"""Custom spaCy pipeline: Matcher + DependencyMatcher clause/invoice extraction."""
import json
from pathlib import Path
from typing import Dict, List

import spacy
from spacy.language import Language
from spacy.matcher import DependencyMatcher, Matcher
from spacy.tokens import Doc, Span

BASE = Path(__file__).parent
PATTERNS = json.loads((BASE / "clause_patterns.json").read_text(encoding="utf-8"))

Doc.set_extension("clauses", default=[], force=True)
Doc.set_extension("invoice_fields", default={}, force=True)


@Language.factory("sentence_hygiene")
def create_sentence_hygiene(nlp: Language, name: str):
    """Merge '§ 12.3' / 'Section 4(b)' style tokens so parser sees a single reference node."""
    def component(doc: Doc) -> Doc:
        matcher = Matcher(nlp.vocab)
        matcher.add("SECTION_REF", [[{"LOWER": {"IN": ["section", "clause", "article"]}}, {"TEXT": {"REGEX": r"^\d+(\.\d+)*(\([a-z]\))?$"}}]])
        spans = [doc[s:e] for _, s, e in matcher(doc)]
        with doc.retokenize() as retok:
            for span in spacy.util.filter_spans(spans):
                retok.merge(span)
        return doc
    return component


@Language.factory("clause_extractor")
class ClauseExtractor:
    def __init__(self, nlp: Language, name: str):
        self.nlp = nlp
        self.matcher = Matcher(nlp.vocab)
        for label, pats in PATTERNS["token_patterns"].items():
            self.matcher.add(label, pats)
        self.dep = DependencyMatcher(nlp.vocab)
        for label, pats in PATTERNS["dependency_patterns"].items():
            self.dep.add(label, pats)

    def __call__(self, doc: Doc) -> Doc:
        found = []
        for match_id, start, end in self.matcher(doc):
            found.append({"type": self.nlp.vocab.strings[match_id], "text": doc[start:end].text, "sent": doc[start:end].sent.text})
        for match_id, token_ids in self.dep(doc):
            label = self.nlp.vocab.strings[match_id]
            toks = sorted(token_ids)
            found.append({"type": label, "text": " ".join(doc[i].text for i in toks), "sent": doc[toks[0]].sent.text})
        doc._.clauses = found
        return doc


def build_nlp(model: str = "en_core_web_sm") -> Language:
    nlp = spacy.load(model, disable=["lemmatizer"])
    nlp.add_pipe("sentence_hygiene", before="parser")
    nlp.add_pipe("clause_extractor", last=True)
    return nlp


def extract_invoice_fields(doc: Doc) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    for ent in doc.ents:
        if ent.label_ == "MONEY" and "total" in ent.sent.text.lower():
            fields["total_amount"] = ent.text
        elif ent.label_ == "DATE" and "due" in ent.sent.text.lower():
            fields["due_date"] = ent.text
        elif ent.label_ == "ORG" and "vendor" not in fields:
            fields["vendor"] = ent.text
    return fields


def process(texts: List[str], nlp: Language = None):
    nlp = nlp or build_nlp()
    results = []
    for doc in nlp.pipe(texts, batch_size=64, n_process=1):
        doc._.invoice_fields = extract_invoice_fields(doc)
        results.append({"clauses": doc._.clauses, "invoice": doc._.invoice_fields})
    return results


if __name__ == "__main__":
    rows = [json.loads(l) for l in (BASE / "data" / "contracts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for row, out in zip(rows, process([r["text"] for r in rows])):
        print(row["id"], json.dumps(out, indent=2))
