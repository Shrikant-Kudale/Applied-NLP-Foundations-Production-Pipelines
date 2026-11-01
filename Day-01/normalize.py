"""Unicode hygiene and symbol-preserving text cleaning."""
import re
import unicodedata
from typing import Dict, List, Tuple

ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTISPACE = re.compile(r"[ \t\u00a0]+")
QUOTE_MAP = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2212": "-"}

# Spans that must survive cleaning byte-for-byte (dosage, money, percent, ICD-10, tickers, ranges).
PROTECTED_PATTERNS = [
    re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|μg|g|ml|mL|mmol/L|mg/dL|IU|U)\b(?:/\w+)?"),
    re.compile(r"[$€£₹¥]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:bn|mn|M|B|K|crore|lakh))?"),
    re.compile(r"[±≥≤<>]=?\s?\d+(?:\.\d+)?%?"),
    re.compile(r"\b\d+(?:\.\d+)?\s?%"),
    re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d{1,4})?\b"),   # ICD-10 codes
    re.compile(r"\b[A-Z]{1,5}:[A-Z]{2,5}\b"),          # exchange:ticker
]


def protect(text: str) -> Tuple[str, Dict[str, str]]:
    slots: Dict[str, str] = {}

    def _sub(match: "re.Match") -> str:
        key = f"\ue000{len(slots)}\ue001"
        slots[key] = match.group(0)
        return key

    for pat in PROTECTED_PATTERNS:
        text = pat.sub(_sub, text)
    return text, slots


def restore(text: str, slots: Dict[str, str]) -> str:
    for key, value in slots.items():
        text = text.replace(key, value)
    return text


def normalize_text(text: str, lowercase: bool = False) -> str:
    """NFKC -> strip invisibles -> protect symbols -> collapse whitespace -> restore."""
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text)
    text = CONTROL.sub(" ", text)
    for src, dst in QUOTE_MAP.items():
        text = text.replace(src, dst)
    text, slots = protect(text)
    text = MULTISPACE.sub(" ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    if lowercase:
        text = text.lower()
    return restore(text, slots)


def strip_html_and_urls(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", "<URL>", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "<EMAIL>", text)
    return text


def normalize_corpus(records: List[dict], text_key: str = "text") -> List[dict]:
    out = []
    for rec in records:
        cleaned = normalize_text(strip_html_and_urls(rec[text_key]))
        out.append({**rec, "clean_text": cleaned})
    return out


if __name__ == "__main__":
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in Path(__file__).with_name("data").joinpath("raw_texts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in normalize_corpus(rows):
        print(row["id"], "|", row["clean_text"])
