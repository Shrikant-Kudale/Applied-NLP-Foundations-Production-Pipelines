"""ROUGE and BERTScore evaluation for extractive vs abstractive summaries."""
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List

from bert_score import score as bert_score
from rouge_score import rouge_scorer

from textrank_extractive import textrank_summary

BASE = Path(__file__).parent


def rouge_eval(preds: List[str], refs: List[str]) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg = {"rouge1": [], "rouge2": [], "rougeL": []}
    for p, r in zip(preds, refs):
        for k, v in scorer.score(r, p).items():
            agg[k].append(v.fmeasure)
    return {k: round(mean(v), 4) for k, v in agg.items()}


def bertscore_eval(preds: List[str], refs: List[str], lang: str = "en") -> Dict[str, float]:
    P, R, F1 = bert_score(preds, refs, lang=lang, rescale_with_baseline=True)
    return {"precision": float(P.mean()), "recall": float(R.mean()), "f1": float(F1.mean())}


if __name__ == "__main__":
    rows = [json.loads(l) for l in (BASE / "data" / "articles.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = [r["reference_summary"] for r in rows]
    extractive = [textrank_summary(r["text"], 2) for r in rows]
    print("TextRank ROUGE   :", rouge_eval(extractive, refs))
    print("TextRank BERTScore:", bertscore_eval(extractive, refs))
