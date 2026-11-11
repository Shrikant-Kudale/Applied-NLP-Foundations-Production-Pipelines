"""Extractive QA inference: start/end logits, n-best span search, null-score threshold for unanswerable questions."""
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from qa_windows import prepare_inference_features

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "qa_config.yml").read_text(encoding="utf-8"))


class ExtractiveQA:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(CFG["model_name"])
        self.model = AutoModelForQuestionAnswering.from_pretrained(CFG["model_name"]).eval()

    @torch.inference_mode()
    def answer(self, question: str, context: str) -> Dict:
        enc, offsets, seq_ids = prepare_inference_features(question, context, self.tok, CFG["max_length"], CFG["stride"])
        out = self.model(**{k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")})
        start_logits, end_logits = out.start_logits.numpy(), out.end_logits.numpy()

        best_null = min(float(s[0] + e[0]) for s, e in zip(start_logits, end_logits))   # min over windows
        candidates: List[Dict] = []
        for w in range(len(start_logits)):
            s_idx = np.argsort(start_logits[w])[::-1][:CFG["n_best"]]
            e_idx = np.argsort(end_logits[w])[::-1][:CFG["n_best"]]
            for s in s_idx:
                for e in e_idx:
                    if seq_ids[w][s] != 1 or seq_ids[w][e] != 1:
                        continue
                    if e < s or e - s + 1 > CFG["max_answer_tokens"]:
                        continue
                    candidates.append({"text": context[offsets[w][s][0]:offsets[w][e][1]],
                                       "score": float(start_logits[w][s] + end_logits[w][e]), "window": w})
        if not candidates:
            return {"answer": "", "answerable": False, "null_score": best_null}
        best = max(candidates, key=lambda c: c["score"])
        # SQuAD v2 rule: answer iff best_span_score - null_score > threshold.
        answerable = (best["score"] - best_null) > CFG["no_answer_threshold"]
        return {"answer": best["text"] if answerable else "", "answerable": answerable,
                "span_score": best["score"], "null_score": best_null, "margin": best["score"] - best_null}


def tune_threshold(margins: List[float], is_answerable: List[bool]) -> float:
    """Pick the margin threshold that maximises answerable/unanswerable accuracy on a dev set."""
    best_t, best_acc = 0.0, -1.0
    for t in np.linspace(min(margins), max(margins), 100):
        acc = float(np.mean([(m > t) == a for m, a in zip(margins, is_answerable)]))
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t


if __name__ == "__main__":
    import json
    qa = ExtractiveQA()
    for line in (BASE / "data" / "squad_style.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            print(r["id"], qa.answer(r["question"], r["context"]))
