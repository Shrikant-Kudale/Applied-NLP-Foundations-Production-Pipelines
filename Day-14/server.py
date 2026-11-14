"""FastAPI NLP microservice with ONNX Runtime and asyncio dynamic batching."""
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "serving_config.yml").read_text(encoding="utf-8"))


class PredictRequest(BaseModel):
    texts: List[str] = Field(min_length=1, max_length=64)


class DynamicBatcher:
    """Collects requests until max_batch_size or max_wait_ms, runs one ONNX call, fans results back out."""

    def __init__(self, session: ort.InferenceSession, tok, max_batch: int, max_wait_ms: float, max_length: int):
        self.session, self.tok = session, tok
        self.max_batch, self.max_wait, self.max_length = max_batch, max_wait_ms / 1000.0, max_length
        self.queue: asyncio.Queue = asyncio.Queue()
        self.task: asyncio.Task = None

    async def start(self):
        self.task = asyncio.create_task(self._loop())

    async def stop(self):
        if self.task:
            self.task.cancel()

    async def submit(self, text: str) -> np.ndarray:
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((text, fut))
        return await fut

    async def _loop(self):
        while True:
            text, fut = await self.queue.get()
            batch = [(text, fut)]
            deadline = time.monotonic() + self.max_wait
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), timeout=remaining))
                except asyncio.TimeoutError:
                    break
            texts = [t for t, _ in batch]
            logits = await asyncio.get_running_loop().run_in_executor(None, self._infer, texts)
            for (_, f), row in zip(batch, logits):
                if not f.done():
                    f.set_result(row)

    def _infer(self, texts: List[str]) -> np.ndarray:
        enc = self.tok(texts, return_tensors="np", padding=True, truncation=True, max_length=self.max_length)
        feed = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
        return self.session.run(["logits"], feed)[0]


state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = BASE / "models" / CFG["serving_model_file"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = CFG["intra_op_threads"]
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    tok = AutoTokenizer.from_pretrained(str(BASE / "models"))
    state["batcher"] = DynamicBatcher(session, tok, CFG["max_batch_size"], CFG["max_wait_ms"], CFG["max_length"])
    await state["batcher"].start()
    yield
    await state["batcher"].stop()


app = FastAPI(title="Low-Latency NLP Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": CFG["serving_model_file"]}


@app.post("/predict")
async def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        rows = await asyncio.gather(*(state["batcher"].submit(t) for t in req.texts))
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc))
    logits = np.stack(rows)
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    labels = CFG["labels"]
    results = [{"label": labels[int(p.argmax())], "score": float(p.max())} for p in probs]
    return {"results": results, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

# Run: uvicorn server:app --host 0.0.0.0 --port 8000 --workers 2
