"""Abstractive summarization with sliding-window map-reduce for long documents."""
from typing import List

import yaml
from pathlib import Path
from transformers import AutoTokenizer, pipeline

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "summarization_config.yml").read_text(encoding="utf-8"))


class LongDocSummarizer:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(CFG["model_name"])
        self.pipe = pipeline("summarization", model=CFG["model_name"], tokenizer=self.tok)

    def chunk(self, text: str) -> List[str]:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        size, stride = CFG["window_tokens"], CFG["stride_tokens"]
        step = size - stride
        windows = [ids[i:i + size] for i in range(0, max(len(ids) - stride, 1), step)]
        return [self.tok.decode(w, skip_special_tokens=True) for w in windows]

    def summarize_chunks(self, chunks: List[str]) -> List[str]:
        outs = self.pipe(chunks, max_length=CFG["map_max_length"], min_length=CFG["map_min_length"],
                         do_sample=False, num_beams=CFG["num_beams"], truncation=True, batch_size=4)
        return [o["summary_text"] for o in outs]

    def summarize(self, text: str, max_rounds: int = 3) -> str:
        chunks = self.chunk(text)
        for _ in range(max_rounds):
            partial = self.summarize_chunks(chunks)                    # MAP
            merged = " ".join(partial)
            if len(self.tok(merged, add_special_tokens=False)["input_ids"]) <= CFG["window_tokens"]:
                break
            chunks = self.chunk(merged)                                # recursive REDUCE input
        final = self.pipe(merged, max_length=CFG["reduce_max_length"], min_length=CFG["reduce_min_length"],
                          do_sample=False, num_beams=CFG["num_beams"], truncation=True)
        return final[0]["summary_text"]


if __name__ == "__main__":
    import json
    row = json.loads((BASE / "data" / "articles.jsonl").read_text(encoding="utf-8").splitlines()[0])
    print(LongDocSummarizer().summarize(row["text"] * 6))
