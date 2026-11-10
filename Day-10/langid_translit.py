"""Script-based language identification, fastText fallback and transliteration normalization."""
import re
import unicodedata
from collections import Counter
from typing import Dict

SCRIPT_RANGES = {
    "Devanagari": (0x0900, 0x097F), "Bengali": (0x0980, 0x09FF), "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF), "Tamil": (0x0B80, 0x0BFF), "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF), "Malayalam": (0x0D00, 0x0D7F), "Arabic": (0x0600, 0x06FF),
    "Cyrillic": (0x0400, 0x04FF), "Han": (0x4E00, 0x9FFF), "Hangul": (0xAC00, 0xD7AF),
}
SCRIPT_TO_LANG = {"Devanagari": "hi", "Bengali": "bn", "Gurmukhi": "pa", "Gujarati": "gu", "Tamil": "ta",
                  "Telugu": "te", "Kannada": "kn", "Malayalam": "ml", "Arabic": "ar", "Cyrillic": "ru",
                  "Han": "zh", "Hangul": "ko"}
HINGLISH_MARKERS = {"hai", "nahi", "kya", "mera", "aap", "kaise", "mujhe", "paisa", "wapas", "karo", "hua", "bhi", "ko", "se"}


def dominant_script(text: str) -> str:
    counts: Counter = Counter()
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[name] += 1
                break
        else:
            if ch.isalpha():
                counts["Latin"] += 1
    return counts.most_common(1)[0][0] if counts else "Unknown"


def detect_language(text: str, fasttext_model=None) -> Dict[str, object]:
    script = dominant_script(text)
    if script in SCRIPT_TO_LANG:
        return {"lang": SCRIPT_TO_LANG[script], "script": script, "confidence": 0.95, "method": "script"}
    tokens = re.findall(r"[a-z]+", text.lower())
    if tokens and sum(t in HINGLISH_MARKERS for t in tokens) / len(tokens) >= 0.2:
        return {"lang": "hi-Latn", "script": "Latin", "confidence": 0.8, "method": "romanized-marker"}
    if fasttext_model is not None:  # lid.176.bin: labels like __label__en
        labels, probs = fasttext_model.predict(text.replace("\n", " "), k=1)
        return {"lang": labels[0].replace("__label__", ""), "script": script, "confidence": float(probs[0]), "method": "fasttext"}
    return {"lang": "en", "script": script, "confidence": 0.5, "method": "default"}


# Normalize Indic variant code points so identical words share one spelling (nukta forms, chandrabindu).
INDIC_FIXES = {"\u0958": "\u0915\u093c", "\u0959": "\u0916\u093c", "\u095a": "\u0917\u093c", "\u095b": "\u091c\u093c",
               "\u095c": "\u0921\u093c", "\u095d": "\u0922\u093c", "\u095e": "\u092b\u093c", "\u095f": "\u092f\u093c"}


def normalize_indic(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for src, dst in INDIC_FIXES.items():
        text = text.replace(src, dst)
    return re.sub(r"[\u200c\u200d]", "", text)


def romanized_to_devanagari_hint(text: str) -> str:
    """Light romanized-Hindi lexicon normalization (mera -> mera; paisa/paise -> paisa) before MT."""
    mapping = {r"\bpaise\b": "paisa", r"\bnai\b": "nahi", r"\bnahin\b": "nahi", r"\bkaise\b": "kaise", r"\bplz\b": "please"}
    for pat, rep in mapping.items():
        text = re.sub(pat, rep, text, flags=re.I)
    return text


if __name__ == "__main__":
    import json
    from pathlib import Path
    for line in (Path(__file__).parent / "data" / "multilingual.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            print(rec["id"], detect_language(normalize_indic(rec["text"])))
