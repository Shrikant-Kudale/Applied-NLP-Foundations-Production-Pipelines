"""INT8 dynamic quantization with ONNX Runtime and accuracy/latency comparison."""
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

BASE = Path(__file__).parent


def quantize(fp32_path: Path, int8_path: Path) -> Path:
    quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QInt8,
                     per_channel=True, reduce_range=False)
    return int8_path


def make_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def benchmark(session: ort.InferenceSession, tok, texts: List[str], runs: int = 20, max_length: int = 128) -> Dict[str, float]:
    enc = tok(texts, return_tensors="np", padding=True, truncation=True, max_length=max_length)
    feed = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
    for _ in range(3):
        session.run(None, feed)                                  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "throughput_items_s": float(len(texts) / (arr.mean() / 1000))}


def agreement(fp32: ort.InferenceSession, int8: ort.InferenceSession, tok, texts: List[str]) -> float:
    enc = tok(texts, return_tensors="np", padding=True, truncation=True, max_length=128)
    feed = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
    a, b = fp32.run(None, feed)[0].argmax(-1), int8.run(None, feed)[0].argmax(-1)
    return float((a == b).mean())


if __name__ == "__main__":
    fp32 = BASE / "models" / "model.onnx"
    int8 = quantize(fp32, BASE / "models" / "model.int8.onnx")
    tok = AutoTokenizer.from_pretrained(str(BASE / "models"))
    batch = ["The delivery was late and support never replied."] * 16
    s32, s8 = make_session(fp32), make_session(int8)
    print("fp32:", benchmark(s32, tok, batch))
    print("int8:", benchmark(s8, tok, batch))
    print("prediction agreement:", agreement(s32, s8, tok, batch))
