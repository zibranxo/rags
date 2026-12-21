"""
Fine-tune the 3-class DistilBERT CRAG evaluator (Spec Section 10).

Updated for Transformers 5.x (`eval_strategy`) with grouped train/val splitting
by chunk_id to prevent passage leakage, full per-class metrics + confusion matrix
export, and model_card.json SHA256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.utils.logger import setup_logger

logger = setup_logger("rags.crag.train")

LABEL2ID = {"Correct": 0, "Ambiguous": 1, "Incorrect": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class CRAGDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_crag_records(data_path: str) -> List[Dict]:
    """Load and validate CRAG JSONL training records."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file '{data_path}' not found. Run bootstrap_data.py first.")

    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("label") not in LABEL2ID:
                raise ValueError(f"Invalid CRAG label '{d.get('label')}' in {data_path}")
            records.append(d)

    if not records:
        raise ValueError(f"Data file '{data_path}' contains no training records.")
    return records


def split_crag_records(
    records: List[Dict],
    val_size: float = 0.3,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split records into train and validation slices.
    Uses GroupShuffleSplit by chunk_id when chunk IDs are present to prevent leakage;
    otherwise falls back to stratified random split.
    """
    groups = [str(r.get("chunk_id", "")) for r in records]
    unique_groups = {g for g in groups if g}
    if len(unique_groups) >= 4 and len(unique_groups) < len(records):
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        train_idx, val_idx = next(splitter.split(records, groups=groups))
        return [records[i] for i in train_idx], [records[i] for i in val_idx]

    labels = [LABEL2ID[r["label"]] for r in records]
    train_r, val_r = train_test_split(
        records, test_size=val_size, random_state=seed, stratify=labels
    )
    return train_r, val_r


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
    logger.info(f"\nConfusion Matrix (Correct/Ambiguous/Incorrect):\n{cm}")
    return {"accuracy": float(acc), "macro_f1": float(macro_f1)}


def train_crag_evaluator(
    data_path: str = "data/crag_bootstrap.jsonl",
    model_out: str = "models/crag_evaluator",
    base_model: str = "distilbert-base-uncased",
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    val_size: float = 0.3,
    seed: int = 42,
    eval_out: str = "eval/crag_eval_results.json",
) -> Dict:
    records = load_crag_records(data_path)
    data_sha = _sha256_file(Path(data_path))
    logger.info(f"Loaded {len(records)} samples from {data_path} (sha256={data_sha[:12]}...)")

    train_records, val_records = split_crag_records(records, val_size=val_size, seed=seed)
    logger.info(f"Split: {len(train_records)} train / {len(val_records)} val (seed={seed})")

    q_train = [r["query"] for r in train_records]
    c_train = [r["chunk_text"] for r in train_records]
    l_train = [LABEL2ID[r["label"]] for r in train_records]

    q_val = [r["query"] for r in val_records]
    c_val = [r["chunk_text"] for r in val_records]
    l_val = [LABEL2ID[r["label"]] for r in val_records]

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    train_encodings = tokenizer(q_train, c_train, truncation=True, padding=True, max_length=512)
    val_encodings = tokenizer(q_val, c_val, truncation=True, padding=True, max_length=512)

    train_dataset = CRAGDataset(train_encodings, l_train)
    val_dataset = CRAGDataset(val_encodings, l_val)

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Evaluating on held-out validation slice...")
    preds_out = trainer.predict(val_dataset)
    y_pred = np.argmax(preds_out.predictions, axis=-1)
    y_true = np.array(l_val)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=["Correct", "Ambiguous", "Incorrect"],
        output_dict=True,
        zero_division=0,
    )

    out_dir = Path(model_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving model to {out_dir}")
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    checksums = {
        p.name: _sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "model_card.json"
    }

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model,
        "data_path": data_path,
        "data_sha256": data_sha,
        "total_samples": len(records),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "val_size": val_size,
        "seed": seed,
        "epochs": epochs,
        "learning_rate": lr,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "labels": ["Correct", "Ambiguous", "Incorrect"],
        "confusion_matrix": cm,
        "classification_report": report,
        "model_out": str(out_dir),
        "artifact_checksums": checksums,
    }

    eval_out_path = Path(eval_out)
    eval_out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "model_card.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(f"CRAG held-out accuracy={acc:.4f}, macro_f1={macro_f1:.4f} -> {eval_out_path}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DistilBERT 3-class CRAG evaluator.")
    parser.add_argument("--data-path", default="data/crag_bootstrap.jsonl")
    parser.add_argument("--model-out", default="models/crag_evaluator")
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--val-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-out", default="eval/crag_eval_results.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_crag_evaluator(
        data_path=args.data_path,
        model_out=args.model_out,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_size=args.val_size,
        seed=args.seed,
        eval_out=args.eval_out,
    )
