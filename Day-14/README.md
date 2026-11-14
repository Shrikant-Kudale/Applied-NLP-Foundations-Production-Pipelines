# Day 14 — Low-Latency Production NLP: ONNX, INT8 Quantization & FastAPI (2026-11-14)

## Linguistic & algorithmic explanation
Training frameworks are not serving frameworks. Exporting to **ONNX** freezes the compute graph, lets ONNX Runtime fuse operators (attention, LayerNorm, GELU) and removes Python overhead. **Dynamic INT8 quantization** stores weights as 8-bit integers and quantizes activations on the fly, shrinking the model ~4× and speeding up CPU matrix multiplies.
**Dynamic batching** groups concurrent requests for a few milliseconds so that one batched forward pass serves many callers, trading a small wait for much higher throughput.

## Mathematical foundations
- Affine quantization: `q = clip(round(x/s) + z, −128, 127)`, `x̂ = s (q − z)`, scale `s = (x_max − x_min)/255`.
- Quantization error per weight bounded by `s/2`; per-channel scales reduce error for outlier channels.
- Batching model: latency `L(b) ≈ L_0 + b·c`, throughput `b / (W + L(b))` where `W` = max wait; choose `b`, `W` to satisfy `p95 ≤ SLO`.
- Little's law: concurrent requests `= throughput × latency`, used to size workers.

## Production latency vs. accuracy trade-offs
| Variant | Size | CPU p50 (batch 16, seq 128) | Accuracy delta |
|---|---|---|---|
| PyTorch FP32 | 1× | baseline | 0 |
| ONNX FP32 | 1× | ~1.3–1.8× faster | 0 (parity ≤ 1e-3) |
| ONNX INT8 dynamic | ~0.25× | ~2–3× faster | typically −0.2 to −1.0 pts |
| Smaller batch wait | lower tail latency | lower throughput | none |
Always run `agreement` on a held-out set before promoting an INT8 model.

## Real-world enterprise use cases
- **Real-time moderation / routing APIs** with p95 < 50 ms on CPU-only nodes.
- **Edge and on-prem deployments** where GPUs are unavailable.
- **Cost reduction:** quantised models cut inference spend for high-volume classification.

## Files
`export_onnx.py`, `quantize.py`, `server.py`, `load_test.py`, `serving_config.yml`, `data/benchmark_texts.jsonl`.
