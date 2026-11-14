"""Export a Hugging Face sequence classifier to ONNX and verify numerical parity."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "serving_config.yml").read_text(encoding="utf-8"))


def export(model_name: str = None, out_dir: Path = None) -> Path:
    model_name = model_name or CFG["model_name"]
    out_dir = out_dir or BASE / "models"
    out_dir.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    sample = tok(["export sample text"], return_tensors="pt", padding="max_length", max_length=CFG["max_length"], truncation=True)
    path = out_dir / "model.onnx"
    torch.onnx.export(
        model, (sample["input_ids"], sample["attention_mask"]), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=CFG["opset"], do_constant_folding=True)
    tok.save_pretrained(str(out_dir))
    return path


def parity_check(onnx_path: Path, model_name: str = None, atol: float = 1e-3) -> float:
    model_name = model_name or CFG["model_name"]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    texts = ["Great service, very happy.", "The product broke after two days."]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=CFG["max_length"])
    with torch.inference_mode():
        ref = model(**enc).logits.numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})[0]
    diff = float(np.max(np.abs(ref - got)))
    assert diff < atol, f"ONNX parity failed: max abs diff {diff}"
    return diff


if __name__ == "__main__":
    p = export()
    print("exported:", p, "max_abs_diff:", parity_check(p))
