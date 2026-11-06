"""Fine-tune DeBERTa-v3 / RoBERTa for multi-label intent classification with the HF Trainer."""
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

BASE = Path(__file__).parent
CFG = yaml.safe_load((BASE / "classifier_config.yml").read_text(encoding="utf-8"))


def prepare():
    rows = [json.loads(l) for l in (BASE / "data" / "intents.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform([r["labels"] for r in rows]).astype("float32")
    ds = Dataset.from_dict({"text": [r["text"] for r in rows], "labels": Y.tolist()})
    return ds.train_test_split(test_size=0.25, seed=42), mlb


class MultiLabelTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.BCEWithLogitsLoss()(outputs.logits, labels.float())
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)
    return {"micro_f1": f1_score(labels, preds, average="micro", zero_division=0),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}


def main():
    splits, mlb = prepare()
    tok = AutoTokenizer.from_pretrained(CFG["model_name"])
    encode = lambda b: tok(b["text"], truncation=True, max_length=CFG["max_length"])
    splits = splits.map(encode, batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(
        CFG["model_name"], num_labels=len(mlb.classes_), problem_type="multi_label_classification",
        id2label=dict(enumerate(mlb.classes_)), label2id={c: i for i, c in enumerate(mlb.classes_)})
    args = TrainingArguments(output_dir=str(BASE / "checkpoints"), **CFG["training"])
    trainer = MultiLabelTrainer(model=model, args=args, train_dataset=splits["train"], eval_dataset=splits["test"],
                                data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(str(BASE / "intent_model"))
    tok.save_pretrained(str(BASE / "intent_model"))


if __name__ == "__main__":
    main()
