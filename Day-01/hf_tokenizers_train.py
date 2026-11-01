"""Train production subword tokenizers with Hugging Face `tokenizers` (Rust)."""
import json
from pathlib import Path

import yaml
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers, decoders

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "tokenizer_config.yml").read_text(encoding="utf-8"))


def corpus_iterator():
    with (BASE / "data" / "raw_texts.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)["text"]


def build_normalizer():
    return normalizers.Sequence([normalizers.NFKC(), normalizers.Replace("\u200b", ""), normalizers.Lowercase()])


def train_bpe():
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = build_normalizer()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=CFG["vocab_size"], special_tokens=CFG["special_tokens"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus_iterator(), trainer)
    return tok


def train_wordpiece():
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = build_normalizer()
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece()
    trainer = trainers.WordPieceTrainer(vocab_size=CFG["vocab_size"], special_tokens=CFG["special_tokens"])
    tok.train_from_iterator(corpus_iterator(), trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    return tok


def train_unigram():
    tok = Tokenizer(models.Unigram())
    tok.normalizer = build_normalizer()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.UnigramTrainer(vocab_size=CFG["vocab_size"], special_tokens=CFG["special_tokens"], unk_token="[UNK]")
    tok.train_from_iterator(corpus_iterator(), trainer)
    return tok


if __name__ == "__main__":
    out = BASE / "artifacts"
    out.mkdir(exist_ok=True)
    probe = "Patient given 5 mg/dL insulin; revenue rose 12.5% to $4.2bn."
    for name, builder in {"bpe": train_bpe, "wordpiece": train_wordpiece, "unigram": train_unigram}.items():
        tokenizer = builder()
        tokenizer.save(str(out / f"{name}.json"))
        enc = tokenizer.encode(probe)
        print(f"{name:10s} n_tokens={len(enc.tokens):3d} fertility={len(enc.tokens)/len(probe.split()):.2f}")
