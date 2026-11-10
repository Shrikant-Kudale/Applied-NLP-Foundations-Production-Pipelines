"""Neural machine translation with NLLB-200 / IndicTrans2 patterns and XLM-R cross-lingual encoding."""
from pathlib import Path
from typing import Dict, List

import torch
import yaml
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "nmt_config.yml").read_text(encoding="utf-8"))
NLLB_CODES: Dict[str, str] = CFG["nllb_codes"]


class NLLBTranslator:
    def __init__(self, model_name: str = None, device: str = None):
        self.name = model_name or CFG["nllb_model"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.name).to(self.device).eval()

    @torch.inference_mode()
    def translate(self, texts: List[str], src: str, tgt: str = "en", num_beams: int = 4, max_new_tokens: int = 200) -> List[str]:
        self.tok.src_lang = NLLB_CODES[src]
        batch = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
        out = self.model.generate(**batch, forced_bos_token_id=self.tok.convert_tokens_to_ids(NLLB_CODES[tgt]),
                                  num_beams=num_beams, max_new_tokens=max_new_tokens)
        return self.tok.batch_decode(out, skip_special_tokens=True)


class CrossLingualEncoder:
    """XLM-RoBERTa mean-pooled embeddings: parallel sentences land close in a shared space."""

    def __init__(self, name: str = "xlm-roberta-base"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    @torch.inference_mode()
    def encode(self, texts: List[str]) -> torch.Tensor:
        batch = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(pooled, dim=-1)


def route_translation(records: List[dict], translator: NLLBTranslator, lang_detector) -> List[dict]:
    """Group by detected language so each generate() call uses one source-language code."""
    groups: Dict[str, List[dict]] = {}
    for rec in records:
        lang = lang_detector(rec["text"])["lang"]
        groups.setdefault(lang if lang in NLLB_CODES else "en", []).append(rec)
    out = []
    for lang, items in groups.items():
        if lang == "en":
            out.extend({**r, "translation": r["text"], "src_lang": "en"} for r in items)
            continue
        outs = translator.translate([r["text"] for r in items], src=lang)
        out.extend({**r, "translation": t, "src_lang": lang} for r, t in zip(items, outs))
    return out
