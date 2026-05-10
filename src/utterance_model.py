"""
Utterance-level sentiment classifier.

Fine-tunes distilbert-base-uncased on individual transcript sentences.
Labels: neutral | positive | negative  (3 classes, ~4 300 total utterances)

Class distribution: neutral 56%, positive 27%, negative 17%
→ we pass class_weight to the loss via a custom Trainer subclass.
"""

import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
import evaluate

BASE_MODEL = "distilbert-base-uncased"
MAX_LEN    = 128


class _WeightedTrainer(Trainer):
    """Trainer that applies pre-computed class weights to the cross-entropy loss."""

    def __init__(self, class_weights: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = torch.nn.functional.cross_entropy(
            logits,
            labels,
            weight=self.class_weights.to(logits.device),
        )
        return (loss, outputs) if return_outputs else loss


class UtteranceSentimentModel:
    def __init__(self, model_dir: str = "models/utterance"):
        self.model_dir  = Path(model_dir)
        self.tokenizer  = None
        self.model      = None
        self.id2label: Dict[int, str] = {}
        self.label2id: Dict[str, int] = {}

    # ── Training ──────────────────────────────────────────────────────────────

    def train(
        self,
        sentences: List[str],
        labels: List[str],
        epochs: int = 4,
        batch_size: int = 32,
    ) -> dict:
        os.makedirs(self.model_dir, exist_ok=True)

        le = LabelEncoder().fit(labels)
        classes  = le.classes_.tolist()
        y_int    = le.transform(labels).tolist()
        self.id2label = {i: c for i, c in enumerate(classes)}
        self.label2id = {c: i for i, c in enumerate(classes)}

        print(f"Utterance classes: {classes}")
        _print_dist(labels, "Utterance label distribution")

        # Stratified split
        X_tr, X_val, y_tr, y_val = train_test_split(
            sentences, y_int, test_size=0.15, random_state=42, stratify=y_int
        )

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL,
            num_labels=len(classes),
            id2label=self.id2label,
            label2id=self.label2id,
        )

        train_ds = self._tokenize(X_tr, y_tr)
        val_ds   = self._tokenize(X_val, y_val)

        # Class weights to handle 56/27/17 imbalance
        weights = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y_int)
        class_weights = torch.tensor(weights, dtype=torch.float)

        f1_metric = evaluate.load("f1")

        def compute_metrics(eval_pred):
            logits, labs = eval_pred
            preds = np.argmax(logits, axis=-1)
            return f1_metric.compute(predictions=preds, references=labs, average="weighted")

        args = TrainingArguments(
            output_dir=str(self.model_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=64,
            learning_rate=2e-5,
            weight_decay=0.01,
            warmup_ratio=0.1,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            logging_steps=50,
            fp16=torch.cuda.is_available(),
            report_to="none",
        )

        trainer = _WeightedTrainer(
            class_weights=class_weights,
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=DataCollatorWithPadding(self.tokenizer),
            compute_metrics=compute_metrics,
        )

        print(f"\nFine-tuning {BASE_MODEL} for utterance sentiment …")
        trainer.train()

        trainer.save_model(str(self.model_dir))
        self.tokenizer.save_pretrained(str(self.model_dir))
        self._save_meta()

        results = trainer.evaluate()
        print(f"\nValidation weighted-F1: {results.get('eval_f1', 0):.3f}")
        return results

    # ── Inference ─────────────────────────────────────────────────────────────

    def load(self, model_dir: str = None):
        d = Path(model_dir or self.model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(d))
        self.model     = AutoModelForSequenceClassification.from_pretrained(str(d))
        self.model.eval()
        with open(d / "label_meta.json") as f:
            meta = json.load(f)
        self.id2label = {int(k): v for k, v in meta["id2label"].items()}
        self.label2id = meta["label2id"]
        print(f"Utterance model loaded from {d}")

    def predict(self, sentences: List[str], batch_size: int = 64) -> List[dict]:
        """
        Returns list of:
          {"label": str, "score": float, "all_scores": {"neutral": f, ...}}
        """
        assert self.model and self.tokenizer, "Call load() before predict()"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device).eval()

        results = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            enc = self.tokenizer(
                batch, truncation=True, max_length=MAX_LEN,
                padding=True, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
            for row in probs:
                top = int(np.argmax(row))
                results.append({
                    "label":      self.id2label[top],
                    "score":      float(row[top]),
                    "all_scores": {self.id2label[j]: float(p) for j, p in enumerate(row)},
                })
        return results

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _tokenize(self, texts: List[str], labels: List[int]) -> Dataset:
        tok = self.tokenizer

        def _fn(batch):
            return tok(batch["text"], truncation=True, max_length=MAX_LEN)

        return (
            Dataset.from_dict({"text": texts, "label": labels})
            .map(_fn, batched=True, remove_columns=["text"])
        )

    def _save_meta(self):
        with open(self.model_dir / "label_meta.json", "w") as f:
            json.dump({"id2label": self.id2label, "label2id": self.label2id}, f, indent=2)


def _print_dist(labels: list[str], title: str):
    from collections import Counter
    total = len(labels)
    print(f"\n{title}:")
    for k, v in Counter(labels).most_common():
        print(f"  {k:<20} {v:>5}  ({100*v/total:.1f}%)")
