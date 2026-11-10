"""Translation quality evaluation: BLEU and chrF++ via sacreBLEU."""
import json
from pathlib import Path
from typing import Dict, List

import sacrebleu

BASE = Path(__file__).parent


def evaluate(hyps: List[str], refs: List[str]) -> Dict[str, float]:
    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="13a")
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)      # word_order=2 -> chrF++
    return {"bleu": round(bleu.score, 2), "chrf++": round(chrf.score, 2), "bleu_signature": str(bleu)}


def per_language(rows: List[dict]) -> Dict[str, Dict[str, float]]:
    by_lang: Dict[str, List[dict]] = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)
    return {lang: evaluate([r["hypothesis"] for r in items], [r["reference"] for r in items]) for lang, items in by_lang.items()}


if __name__ == "__main__":
    rows = [json.loads(l) for l in (BASE / "data" / "mt_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(per_language(rows), indent=2, ensure_ascii=False))
