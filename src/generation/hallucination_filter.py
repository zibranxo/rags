"""
Post-hoc NLI hallucination filter (Spec Section 11).

Splits a generated answer into sentences, checks each sentence's entailment
against its cited chunk(s), flags/strips unsupported sentences, and computes
exact sentence-level hallucination rate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import nltk
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.config import load_yaml_config
from src.utils.logger import setup_logger

logger = setup_logger("rags.generation.hallucination_filter")

_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9._-]+(?:_c\d+)?)\]")
_ABSTENTION_MARKERS = (
    "insufficient context",
    "couldn't find sufficient context",
    "could not find sufficient context",
)
_DEFAULT_ABSTENTION_MSG = (
    "Insufficient context in the corpus to verify a grounded answer to this question."
)


def _load_nli_defaults() -> dict:
    try:
        cfg = load_yaml_config() or {}
        return cfg.get("nli", {}) or {}
    except Exception:
        return {}


def split_sentences(text: str) -> List[str]:
    """Split generated answer into non-empty sentences."""
    if not text or not text.strip():
        return []
    try:
        sents = nltk.sent_tokenize(text.strip())
    except Exception:
        sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sents if s.strip()]


def extract_citations(sentence: str) -> List[str]:
    """Extract inline [chunk_id] citations in order, deduplicated."""
    seen: set[str] = set()
    citations: List[str] = []
    for match in _CITATION_PATTERN.findall(sentence):
        if match not in seen:
            seen.add(match)
            citations.append(match)
    return citations


def resolve_label_indices(id2label: Dict[int, str]) -> Dict[str, int]:
    """
    Dynamically resolve entailment / neutral / contradiction indices from a
    Hugging Face sequence-classification config.id2label map.
    """
    resolved: Dict[str, int] = {}
    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        name = str(raw_label).strip().lower()
        if "entail" in name:
            resolved["entailment"] = idx
        elif "contra" in name:
            resolved["contradiction"] = idx
        elif "neutral" in name:
            resolved["neutral"] = idx

    if "entailment" not in resolved:
        raise ValueError(f"Could not find 'entailment' label in model id2label: {id2label}")
    return resolved


def is_abstention(text: str) -> bool:
    """Return True if the answer explicitly abstains due to insufficient context."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


@dataclass
class SentenceVerification:
    sentence: str
    cited_chunk_ids: List[str]
    label: str
    entailment_score: float
    contradiction_score: float
    kept: bool


@dataclass
class FilterResult:
    filtered_answer: str
    verifications: List[SentenceVerification] = field(default_factory=list)
    total_sentences: int = 0
    flagged_count: int = 0
    hallucination_rate: float = 0.0
    model_name: str = ""
    skipped_reason: Optional[str] = None

    def to_stats(self) -> Dict:
        return {
            "model_name": self.model_name,
            "total_sentences": self.total_sentences,
            "flagged_count": self.flagged_count,
            "hallucination_rate": round(self.hallucination_rate, 4),
            "skipped_reason": self.skipped_reason,
            "verifications": [
                {
                    "sentence": v.sentence,
                    "cited_chunk_ids": v.cited_chunk_ids,
                    "label": v.label,
                    "entailment_score": round(v.entailment_score, 4),
                    "contradiction_score": round(v.contradiction_score, 4),
                    "kept": v.kept,
                }
                for v in self.verifications
            ],
        }


class HallucinationFilter:
    """
    Post-hoc NLI entailment checker for grounded RAG generation.

    Default model is read from config/config.yaml (`nli.model`), falling back
    to `cross-encoder/nli-deberta-v3-base`.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        entailment_threshold: Optional[float] = None,
        strip_unsupported: Optional[bool] = None,
        batch_size: Optional[int] = None,
        strict: bool = False,
    ):
        defaults = _load_nli_defaults()
        self.model_name = model_name or defaults.get("model", "cross-encoder/nli-deberta-v3-base")
        self.entailment_threshold = float(
            entailment_threshold if entailment_threshold is not None else defaults.get("entailment_threshold", 0.5)
        )
        self.strip_unsupported = bool(
            strip_unsupported if strip_unsupported is not None else defaults.get("strip_unsupported", True)
        )
        self.batch_size = int(batch_size if batch_size is not None else defaults.get("batch_size", 16))
        self.strict = strict

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self.label_indices: Dict[str, int] = {}
        self.id2label: Dict[int, str] = {}
        self.loaded = False

    def _ensure_loaded(self) -> bool:
        if self.loaded:
            return True
        try:
            logger.info(f"Loading NLI model {self.model_name} on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            raw_id2label = getattr(self.model.config, "id2label", {}) or {}
            self.id2label = {int(k): str(v) for k, v in raw_id2label.items()}
            self.label_indices = resolve_label_indices(self.id2label)
            self.loaded = True
            logger.info(f"NLI model loaded (labels={self.id2label})")
            return True
        except Exception as e:
            if self.strict:
                raise RuntimeError(f"Failed to load NLI model '{self.model_name}': {e}") from e
            logger.warning(f"Could not load NLI model '{self.model_name}': {e}")
            return False

    def _score_pairs(self, premises: List[str], hypotheses: List[str]) -> List[Dict[str, float]]:
        """Run batched NLI scoring; returns list of {label, entailment, neutral, contradiction}."""
        results: List[Dict[str, float]] = []
        entail_idx = self.label_indices["entailment"]
        contra_idx = self.label_indices.get("contradiction")
        neutral_idx = self.label_indices.get("neutral")

        for start in range(0, len(premises), self.batch_size):
            batch_p = premises[start : start + self.batch_size]
            batch_h = hypotheses[start : start + self.batch_size]
            inputs = self.tokenizer(
                batch_p,
                batch_h,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()

            for row in probs:
                best_idx = int(max(range(len(row)), key=lambda i: row[i]))
                raw_name = self.id2label.get(best_idx, "unknown").lower()
                if "entail" in raw_name:
                    pred_label = "entailment"
                elif "contra" in raw_name:
                    pred_label = "contradiction"
                elif "neutral" in raw_name:
                    pred_label = "neutral"
                else:
                    pred_label = raw_name

                results.append(
                    {
                        "label": pred_label,
                        "entailment": float(row[entail_idx]),
                        "contradiction": float(row[contra_idx]) if contra_idx is not None else 0.0,
                        "neutral": float(row[neutral_idx]) if neutral_idx is not None else 0.0,
                    }
                )
        return results

    def verify_answer(self, answer: str, sources: List[Dict]) -> FilterResult:
        """
        Verify each sentence in `answer` against its cited chunk(s) in `sources`.
        """
        if not answer or not answer.strip():
            return FilterResult(
                filtered_answer="",
                model_name=self.model_name,
                skipped_reason="empty_answer",
            )

        if is_abstention(answer):
            return FilterResult(
                filtered_answer=answer,
                model_name=self.model_name,
                skipped_reason="abstention",
            )

        sentences = split_sentences(answer)
        if not sentences:
            return FilterResult(
                filtered_answer=answer,
                model_name=self.model_name,
                skipped_reason="no_sentences",
            )

        if not self._ensure_loaded():
            return FilterResult(
                filtered_answer=answer,
                total_sentences=len(sentences),
                flagged_count=0,
                hallucination_rate=0.0,
                model_name=self.model_name,
                skipped_reason="model_unavailable",
            )

        source_map = {
            str(s["chunk_id"]): str(s.get("text", ""))
            for s in sources
            if s.get("chunk_id") is not None
        }
        fallback_premise = "\n\n".join(str(s.get("text", "")) for s in sources if s.get("text"))

        premises: List[str] = []
        hypotheses: List[str] = []
        cited_lists: List[List[str]] = []

        for sent in sentences:
            cited = [cid for cid in extract_citations(sent) if cid in source_map]
            premise = "\n\n".join(source_map[cid] for cid in cited) if cited else fallback_premise
            clean_hypothesis = _CITATION_PATTERN.sub("", sent).strip()
            premises.append(premise)
            hypotheses.append(clean_hypothesis or sent)
            cited_lists.append(cited)

        scores = self._score_pairs(premises, hypotheses)

        verifications: List[SentenceVerification] = []
        kept_sentences: List[str] = []
        flagged_count = 0

        for sent, cited, sc in zip(sentences, cited_lists, scores):
            supported = (
                sc["label"] != "contradiction"
                and sc["entailment"] >= self.entailment_threshold
            )
            if not supported:
                flagged_count += 1
            kept = supported or not self.strip_unsupported
            if kept:
                kept_sentences.append(sent)

            verifications.append(
                SentenceVerification(
                    sentence=sent,
                    cited_chunk_ids=cited,
                    label=sc["label"],
                    entailment_score=sc["entailment"],
                    contradiction_score=sc["contradiction"],
                    kept=kept,
                )
            )

        total = len(sentences)
        rate = flagged_count / total if total > 0 else 0.0
        filtered_answer = " ".join(kept_sentences).strip()
        if self.strip_unsupported and not filtered_answer:
            filtered_answer = _DEFAULT_ABSTENTION_MSG

        logger.info(
            f"NLI filter ({self.model_name}): {flagged_count}/{total} flagged "
            f"(rate={rate:.3f}, strip={self.strip_unsupported})"
        )

        return FilterResult(
            filtered_answer=filtered_answer,
            verifications=verifications,
            total_sentences=total,
            flagged_count=flagged_count,
            hallucination_rate=rate,
            model_name=self.model_name,
        )
