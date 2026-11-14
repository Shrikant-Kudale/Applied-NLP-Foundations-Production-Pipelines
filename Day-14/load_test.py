"""Asynchronous load test for the FastAPI service (requires `httpx`)."""
import asyncio
import statistics
import time

import httpx

URL = "http://localhost:8000/predict"
PAYLOAD = {"texts": ["The delivery was late and support never replied.", "Fantastic product, works perfectly."]}


async def worker(client: httpx.AsyncClient, n: int, latencies: list):
    for _ in range(n):
        t0 = time.perf_counter()
        r = await client.post(URL, json=PAYLOAD)
        r.raise_for_status()
        latencies.append((time.perf_counter() - t0) * 1000)


async def main(concurrency: int = 32, per_worker: int = 20):
    latencies: list = []
    async with httpx.AsyncClient(timeout=30) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(client, per_worker, latencies) for _ in range(concurrency)))
        elapsed = time.perf_counter() - t0
    latencies.sort()
    print(f"requests={len(latencies)} rps={len(latencies) / elapsed:.1f} "
          f"p50={statistics.median(latencies):.1f}ms p95={latencies[int(0.95 * len(latencies))]:.1f}ms")


if __name__ == "__main__":
    asyncio.run(main())
