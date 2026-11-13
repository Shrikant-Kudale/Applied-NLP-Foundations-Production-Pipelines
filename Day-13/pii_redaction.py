"""HIPAA / GDPR PII redaction: regex + checksum validation + NER, with reversible pseudonymisation."""
import hashlib
import re
from typing import Dict, List, Tuple

import spacy

PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)\d{3,4}[\s-]?\d{3,4}(?!\d)"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "DOB": re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b"),
    "MRN": re.compile(r"\bMRN[:#\s]*\d{6,10}\b", re.I),
}
NER_LABELS = {"PERSON": "NAME", "GPE": "LOCATION", "LOC": "LOCATION", "ORG": "ORG"}


def luhn_valid(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return len(digits) >= 13 and total % 10 == 0


def verhoeff_like_aadhaar(number: str) -> bool:
    digits = re.sub(r"\D", "", number)
    return len(digits) == 12 and digits[0] not in "01"


class PIIRedactor:
    def __init__(self, salt: str = "rotate-me", use_ner: bool = True, model: str = "en_core_web_sm"):
        self.salt = salt
        self.nlp = spacy.load(model, disable=["lemmatizer", "parser"]) if use_ner else None

    def _find(self, text: str) -> List[Tuple[int, int, str]]:
        spans: List[Tuple[int, int, str]] = []
        for label, pat in PATTERNS.items():
            for m in pat.finditer(text):
                val = m.group(0)
                if label == "CREDIT_CARD" and not luhn_valid(val):
                    continue
                if label == "AADHAAR" and not verhoeff_like_aadhaar(val):
                    continue
                if label == "PHONE" and len(re.sub(r"\D", "", val)) < 10:
                    continue
                spans.append((m.start(), m.end(), label))
        if self.nlp:
            for ent in self.nlp(text).ents:
                if ent.label_ in NER_LABELS:
                    spans.append((ent.start_char, ent.end_char, NER_LABELS[ent.label_]))
        return self._resolve(spans)

    @staticmethod
    def _resolve(spans):
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        kept, last_end = [], -1
        for s in spans:
            if s[0] >= last_end:
                kept.append(s)
                last_end = s[1]
        return kept

    def _token(self, label: str, value: str) -> str:
        return f"[{label}_{hashlib.sha256((self.salt + value).encode()).hexdigest()[:8]}]"

    def redact(self, text: str, mode: str = "mask") -> Dict:
        spans, out, last, vault = self._find(text), [], 0, {}
        for start, end, label in spans:
            value = text[start:end]
            repl = f"[{label}]" if mode == "mask" else self._token(label, value)
            vault[repl] = value if mode == "pseudonymize" else None
            out.append(text[last:start])
            out.append(repl)
            last = end
        out.append(text[last:])
        return {"redacted": "".join(out), "entities": [{"label": l, "start": s, "end": e} for s, e, l in spans],
                "vault": vault if mode == "pseudonymize" else {}}


if __name__ == "__main__":
    r = PIIRedactor()
    print(r.redact("Contact Rohan Mehta at rohan.m@example.com or +91 98765 43210. Card 4111 1111 1111 1111, MRN: 12345678.", "pseudonymize"))
