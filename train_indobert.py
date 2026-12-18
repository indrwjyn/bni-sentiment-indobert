"""Fine-tune IndoBERT (Transformer) untuk Analisis Sentimen Ulasan Aplikasi BNI Play Store.

Menghasilkan model tersimpan di folder ./saved_model agar dapat langsung dimuat oleh app.py.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = os.environ.get("BASE_MODEL", "indobenchmark/indobert-base-p1")
DATA_PATH = Path(os.environ.get("DATA_PATH", "data/dataset_bni_balanced.csv"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "saved_model"))
MAX_LENGTH = 128
EPOCHS = int(os.environ.get("EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32" if torch.cuda.is_available() else "16"))
LEARNING_RATE = 2e-5
SEED = 42


class SentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="binary"),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH.resolve()}")

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Komentar", "label"]).copy()
    df["Komentar"] = df["Komentar"].astype(str).str.strip()
    df = df[df["Komentar"] != ""]
    df["label"] = df["label"].astype(int)

    print(f"Total data bersih: {len(df):,}")
    print("Distribusi kelas:\n", df["Sentimen"].value_counts())

    # Stratified split: 80% train, 10% val, 10% test
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=SEED, stratify=temp_df["label"]
    )
    print(f"Split -> Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "Negatif", 1: "Positif"},
        label2id={"Negatif": 0, "Positif": 1},
    )

    train_ds = SentimentDataset(train_df["Komentar"].tolist(), train_df["label"].tolist(), tokenizer, MAX_LENGTH)
    val_ds = SentimentDataset(val_df["Komentar"].tolist(), val_df["label"].tolist(), tokenizer, MAX_LENGTH)
    test_ds = SentimentDataset(test_df["Komentar"].tolist(), test_df["label"].tolist(), tokenizer, MAX_LENGTH)

    ckpt_dir = OUTPUT_DIR.parent / "checkpoints_indobert"
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs = {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": EPOCHS,
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": BATCH_SIZE * 2,
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "save_total_limit": 1,
        "logging_steps": 100,
        "fp16": torch.cuda.is_available(),
        "seed": SEED,
        "report_to": "none",
    }
    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"

    training_args = TrainingArguments(**ta_kwargs)

    trainer_params = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train()

    print("\n=== Evaluasi pada Test Set ===")
    preds_output = trainer.predict(test_ds)
    y_pred = np.argmax(preds_output.predictions, axis=-1)
    y_true = test_df["label"].to_numpy()
    print(classification_report(y_true, y_pred, target_names=["Negatif", "Positif"], digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nModel & tokenizer berhasil disimpan ke: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
