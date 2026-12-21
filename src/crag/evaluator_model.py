"""
CRAG 3-class DistilBERT evaluator (Correct / Ambiguous / Incorrect).
"""

from __future__ import annotations

from typing import Dict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.logger import setup_logger

logger = setup_logger("rags.crag.evaluator")

DEFAULT_ID2LABEL = {0: "Correct", 1: "Ambiguous", 2: "Incorrect"}


class CRAGEvaluator:
    def __init__(self, model_path: str = "models/crag_evaluator", strict: bool = False):
        self.model_path = model_path
        self.strict = strict
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.id2label: Dict[int, str] = dict(DEFAULT_ID2LABEL)
        self.tokenizer = None
        self.model = None
        self.loaded = False

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
            self.model.eval()
            cfg_id2label = getattr(getattr(self.model, "config", None), "id2label", None)
            if isinstance(cfg_id2label, dict) and cfg_id2label:
                try:
                    self.id2label = {int(k): str(v) for k, v in cfg_id2label.items()}
                except (TypeError, ValueError):
                    self.id2label = dict(DEFAULT_ID2LABEL)
            self.loaded = True
            logger.info(f"Loaded CRAG evaluator from {model_path} (labels={self.id2label})")
        except Exception as e:
            if self.strict:
                raise FileNotFoundError(
                    f"Failed to load CRAG model from '{model_path}': {e}. "
                    f"Train it with src/crag/train_evaluator.py or copy trained weights there."
                ) from e
            logger.warning(f"Could not load CRAG model from {model_path}: {e}")
            self.loaded = False

    def predict_with_scores(self, query: str, chunk_text: str) -> Dict:
        """
        Evaluate if a chunk can answer the query and return label + class probabilities.
        """
        if not self.loaded:
            if self.strict:
                raise FileNotFoundError(f"CRAG model not loaded from '{self.model_path}'.")
            return {
                "label": "Correct",
                "scores": {"Correct": 1.0, "Ambiguous": 0.0, "Incorrect": 0.0},
                "fallback": True,
            }

        inputs = self.tokenizer(
            query,
            chunk_text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().tolist()

        pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        scores = {self.id2label[i]: float(p) for i, p in enumerate(probs) if i in self.id2label}
        return {
            "label": self.id2label[pred_idx],
            "scores": scores,
            "fallback": False,
        }

    def evaluate(self, query: str, chunk_text: str) -> str:
        """
        Evaluate if a chunk can answer the query.
        Returns: 'Correct', 'Ambiguous', or 'Incorrect'
        """
        return self.predict_with_scores(query, chunk_text)["label"]
