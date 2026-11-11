"""Stride-based overlapping context windows and feature preparation for extractive QA."""
from typing import Dict, List

from transformers import AutoTokenizer, PreTrainedTokenizerFast


def prepare_train_features(examples: Dict[str, List], tokenizer: PreTrainedTokenizerFast,
                           max_length: int = 384, stride: int = 128) -> Dict[str, List]:
    """SQuAD v2 style: map answer char spans to token start/end; unanswerable -> CLS (index 0)."""
    questions = [q.lstrip() for q in examples["question"]]
    enc = tokenizer(questions, examples["context"], truncation="only_second", max_length=max_length, stride=stride,
                    return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")
    sample_map = enc.pop("overflow_to_sample_mapping")
    offsets_all = enc.pop("offset_mapping")
    enc["start_positions"], enc["end_positions"] = [], []
    for i, offsets in enumerate(offsets_all):
        ids = enc["input_ids"][i]
        cls_idx = ids.index(tokenizer.cls_token_id)
        seq_ids = enc.sequence_ids(i)
        answers = examples["answers"][sample_map[i]]
        if len(answers["answer_start"]) == 0:
            enc["start_positions"].append(cls_idx)
            enc["end_positions"].append(cls_idx)
            continue
        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])
        ts = 0
        while seq_ids[ts] != 1:
            ts += 1
        te = len(ids) - 1
        while seq_ids[te] != 1:
            te -= 1
        if not (offsets[ts][0] <= start_char and offsets[te][1] >= end_char):
            enc["start_positions"].append(cls_idx)      # answer lives in another window
            enc["end_positions"].append(cls_idx)
        else:
            while ts < len(offsets) and offsets[ts][0] <= start_char:
                ts += 1
            enc["start_positions"].append(ts - 1)
            while offsets[te][1] >= end_char:
                te -= 1
            enc["end_positions"].append(te + 1)
    return enc


def prepare_inference_features(question: str, context: str, tokenizer: PreTrainedTokenizerFast,
                               max_length: int = 384, stride: int = 128):
    enc = tokenizer(question.lstrip(), context, truncation="only_second", max_length=max_length, stride=stride,
                    return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length", return_tensors="pt")
    sequence_ids = [enc.sequence_ids(i) for i in range(len(enc["input_ids"]))]
    offsets = enc.pop("offset_mapping").tolist()
    enc.pop("overflow_to_sample_mapping", None)
    return enc, offsets, sequence_ids
