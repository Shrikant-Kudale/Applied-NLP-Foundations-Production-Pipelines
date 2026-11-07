"""BIO <-> BILOU conversion, span extraction and label alignment for subword tokenizers."""
from typing import List, Tuple

Span = Tuple[int, int, str]  # (start_token, end_token_exclusive, label)


def spans_to_bio(n_tokens: int, spans: List[Span]) -> List[str]:
    tags = ["O"] * n_tokens
    for start, end, label in spans:
        tags[start] = f"B-{label}"
        for i in range(start + 1, end):
            tags[i] = f"I-{label}"
    return tags


def bio_to_bilou(tags: List[str]) -> List[str]:
    out = list(tags)
    for i, tag in enumerate(tags):
        if tag == "O":
            continue
        prefix, label = tag.split("-", 1)
        nxt_inside = i + 1 < len(tags) and tags[i + 1] == f"I-{label}"
        if prefix == "B":
            out[i] = f"B-{label}" if nxt_inside else f"U-{label}"
        else:
            out[i] = f"I-{label}" if nxt_inside else f"L-{label}"
    return out


def bilou_to_spans(tags: List[str]) -> List[Span]:
    spans, start, cur = [], None, None
    for i, tag in enumerate(tags):
        if tag == "O":
            start, cur = None, None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "U":
            spans.append((i, i + 1, label))
        elif prefix == "B":
            start, cur = i, label
        elif prefix == "L" and start is not None and cur == label:
            spans.append((start, i + 1, label))
            start, cur = None, None
    return spans


def bio_to_spans(tags: List[str]) -> List[Span]:
    """Lenient decoder: treats a stray I-X as the beginning of an entity."""
    spans, start, cur = [], None, None
    for i, tag in enumerate(tags + ["O"]):
        prefix, label = (tag.split("-", 1) + [None])[:2] if tag != "O" else ("O", None)
        if start is not None and (prefix in ("O", "B") or label != cur):
            spans.append((start, i, cur))
            start, cur = None, None
        if prefix == "B" or (prefix == "I" and start is None):
            start, cur = i, label
    return spans


def align_labels_to_subwords(word_ids: List[int], word_tags: List[str], label2id: dict, scheme: str = "first") -> List[int]:
    """HF alignment: label first subword (or all, converting B- to I-); -100 masks special/continuation tokens."""
    aligned, prev = [], None
    for wid in word_ids:
        if wid is None:
            aligned.append(-100)
        elif wid != prev:
            aligned.append(label2id[word_tags[wid]])
        elif scheme == "all":
            tag = word_tags[wid]
            aligned.append(label2id[tag.replace("B-", "I-")] if tag.startswith("B-") else label2id[tag])
        else:
            aligned.append(-100)
        prev = wid
    return aligned


if __name__ == "__main__":
    tokens = "Apple acquired Beats Electronics in Cupertino".split()
    bio = spans_to_bio(len(tokens), [(0, 1, "ORG"), (2, 4, "ORG"), (5, 6, "LOC")])
    bilou = bio_to_bilou(bio)
    print(list(zip(tokens, bio, bilou)))
    print(bilou_to_spans(bilou))
