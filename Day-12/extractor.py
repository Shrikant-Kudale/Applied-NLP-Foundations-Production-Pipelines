"""Hybrid information extraction: regex + spaCy rules + coreference heuristics + zero-shot transformer -> Pydantic."""
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import spacy
from pydantic import ValidationError
from transformers import pipeline

from schemas import EmailRequest, InvoiceRecord

BASE = Path(__file__).parent
INVOICE_RE = re.compile(r"\b[A-Z]{2,5}-\d{4}-\d{3,6}\b")
ORDER_RE = re.compile(r"\b(?:order|ord)[\s#:]*([A-Z]?\d{5,10})\b", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
MONEY_RE = re.compile(r"(?P<cur>USD|EUR|INR|GBP|[$€£₹])\s?(?P<amt>\d[\d,]*(?:\.\d+)?)")
CUR_MAP = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}
DATE_FORMATS = ("%d %B %Y", "%B %d, %Y", "%Y-%m-%d", "%d/%m/%Y", "%d %b %Y")
INTENTS = ["refund request", "order status", "invoice query", "technical issue", "account change"]


def parse_date(text: str) -> Optional[str]:
    text = text.strip().rstrip(".,")
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def resolve_pronouns(text: str, nlp) -> str:
    """Heuristic coreference: replace 'it/they/the company' with the nearest preceding ORG within 2 sentences."""
    doc = nlp(text)
    last_org: Optional[str] = None
    out, sent_since = [], 0
    for sent in doc.sents:
        orgs = [e.text for e in sent.ents if e.label_ == "ORG"]
        tokens = []
        for tok in sent:
            if tok.lower_ in {"it", "they", "them"} and last_org and sent_since <= 2 and tok.dep_ in {"nsubj", "dobj", "pobj"}:
                tokens.append(last_org + tok.whitespace_)
            else:
                tokens.append(tok.text_with_ws)
        out.append("".join(tokens))
        if orgs:
            last_org, sent_since = orgs[-1], 0
        else:
            sent_since += 1
    return "".join(out)


class StructuredExtractor:
    def __init__(self, zero_shot_model: str = "facebook/bart-large-mnli"):
        self.nlp = spacy.load("en_core_web_sm")
        ruler = self.nlp.add_pipe("entity_ruler", before="ner")
        ruler.add_patterns([{"label": "INVOICE_NO", "pattern": [{"TEXT": {"REGEX": r"^[A-Z]{2,5}-\d{4}-\d{3,6}$"}}]}])
        self.zs = pipeline("zero-shot-classification", model=zero_shot_model)

    def extract_invoice(self, text: str) -> Dict:
        doc = self.nlp(resolve_pronouns(text, self.nlp))
        money = [(CUR_MAP.get(m["cur"], m["cur"]), float(m["amt"].replace(",", ""))) for m in MONEY_RE.finditer(text)]
        total = next((a for c, a in money if re.search(r"total", text, re.I)), money[-1][1] if money else 0.0)
        dates = [parse_date(e.text) for e in doc.ents if e.label_ == "DATE"]
        due = next((d for e in doc.ents if e.label_ == "DATE" and "due" in e.sent.text.lower() for d in [parse_date(e.text)] if d), None)
        issue = next((d for d in dates if d and d != due), None)
        vendor = next((e.text for e in doc.ents if e.label_ == "ORG"), "UNKNOWN")
        payload = {"invoice_number": (INVOICE_RE.findall(text) or ["XX-0000-000"])[0], "vendor": vendor,
                   "issue_date": issue, "due_date": due, "currency": money[0][0] if money else "USD", "total_amount": total}
        return self._validate(InvoiceRecord, payload)

    def extract_email(self, text: str) -> Dict:
        sender = EMAIL_RE.search(text)
        persons = [e.text for e in self.nlp(text).ents if e.label_ == "PERSON"]
        intent = self.zs(text, INTENTS)["labels"][0]
        deadline = next((parse_date(e.text) for e in self.nlp(text).ents if e.label_ == "DATE" and parse_date(e.text)), None)
        urgency = "high" if re.search(r"\b(urgent|asap|immediately|today)\b", text, re.I) else "normal"
        payload = {"sender_name": persons[-1] if persons else None, "sender_email": sender.group(0) if sender else None,
                   "intent": intent, "order_ids": ORDER_RE.findall(text),
                   "mentioned_amounts": [float(m["amt"].replace(",", "")) for m in MONEY_RE.finditer(text)],
                   "deadline": deadline, "urgency": urgency}
        return self._validate(EmailRequest, payload)

    @staticmethod
    def _validate(model, payload: Dict) -> Dict:
        try:
            return {"ok": True, "data": json.loads(model(**payload).model_dump_json())}
        except ValidationError as exc:
            return {"ok": False, "errors": exc.errors(include_url=False), "raw": payload}


if __name__ == "__main__":
    ex = StructuredExtractor()
    for line in (BASE / "data" / "documents.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            fn = ex.extract_invoice if rec["kind"] == "invoice" else ex.extract_email
            print(rec["id"], json.dumps(fn(rec["text"]), indent=2, default=str))
