"""
Bootstrap 3-class CRAG training data from the ChromaDB corpus or a gold QA set.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Set, Tuple

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.generation.llm_client import LLMClient
from src.ingestion.indexer import COLLECTION_NAME, _get_client
from src.utils.logger import setup_logger

logger = setup_logger("rags.crag.bootstrap")

PROMPT = """You are an expert AI assistant tasked with generating queries to train a Retrieval-Augmented Generation (RAG) classification model.
Given the following context passage, generate EXACTLY three questions:

1. A "Correct" question: This question should be fully and perfectly answered by the information in the passage.
2. An "Ambiguous" question: This question should be related to the passage, and the passage should provide partial information, but it requires MORE context to fully answer. For example, asking about a specific detail not mentioned, or a broader concept that the passage only touches upon.
3. An "Incorrect" question: This question should sound like it COULD be related to the passage's topic (e.g. same field of study), but the passage provides absolutely NO information to answer it.

Output the result strictly in this format, with one question per line, no extra text:
[Correct] <question>
[Ambiguous] <question>
[Incorrect] <question>

Context Passage:
{text}
"""


def parse_bootstrap_response(text: str) -> List[Tuple[str, str]]:
    """Parse '[Label] question' lines from the LLM output."""
    parsed: List[Tuple[str, str]] = []
    for raw_line in (text or "").strip().splitlines():
        line = raw_line.strip()
        label = None
        question = ""
        if line.startswith("[Correct]"):
            label = "Correct"
            question = line.replace("[Correct]", "", 1).strip()
        elif line.startswith("[Ambiguous]"):
            label = "Ambiguous"
            question = line.replace("[Ambiguous]", "", 1).strip()
        elif line.startswith("[Incorrect]"):
            label = "Incorrect"
            question = line.replace("[Incorrect]", "", 1).strip()
        if label and question:
            parsed.append((label, question))
    return parsed


def _load_existing_chunk_ids(out_path: Path) -> Set[str]:
    done: Set[str] = set()
    if not out_path.exists():
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("chunk_id"):
                    done.add(str(rec["chunk_id"]))
            except json.JSONDecodeError:
                continue
    return done


def generate_bootstrap_data(
    num_chunks: int = 50,
    out_file: str = "data/crag_bootstrap.jsonl",
    provider: str | None = None,
    model: str | None = None,
    seed: int = 42,
    resume: bool = True,
    persist_dir: str = "chroma_db",
) -> int:
    """Generate (query, chunk, label) triples with per-chunk flushing and resume support."""
    client = _get_client(persist_dir)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception as e:
        raise RuntimeError(f"Failed to get collection '{COLLECTION_NAME}' from '{persist_dir}': {e}") from e

    result = collection.get(include=["metadatas", "documents"])
    ids = result["ids"]
    metadatas = result["metadatas"]
    documents = result["documents"]

    if not ids:
        raise RuntimeError("No chunks in ChromaDB collection. Run ingest first.")

    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_existing_chunk_ids(out_path) if resume else set()

    child_indices = [
        i
        for i, m in enumerate(metadatas)
        if not (m or {}).get("is_parent", False) and ids[i] not in done_ids
    ]

    rng = random.Random(seed)
    if len(child_indices) < num_chunks:
        logger.warning(f"Only {len(child_indices)} unprocessed child chunks available; using all of them.")
        sampled_indices = child_indices
    else:
        sampled_indices = rng.sample(child_indices, num_chunks)

    if not sampled_indices:
        logger.info(f"All requested chunks already present in {out_path}.")
        return 0

    llm = LLMClient(provider=provider, model=model)
    mode = "a" if (resume and out_path.exists()) else "w"
    written = 0

    logger.info(f"Bootstrapping {len(sampled_indices)} chunks -> ~{len(sampled_indices)*3} training pairs...")
    with open(out_path, mode, encoding="utf-8") as f:
        for idx in sampled_indices:
            chunk_id = ids[idx]
            meta = metadatas[idx] or {}
            text = documents[idx]
            try:
                resp = llm.generate(
                    system_prompt="You are a data generation assistant.",
                    user_prompt=PROMPT.format(text=text),
                    temperature=0.7,
                    max_tokens=300,
                )
                pairs = parse_bootstrap_response(resp.text)
                for label, q in pairs:
                    record = {
                        "query": q,
                        "chunk_id": chunk_id,
                        "paper_id": meta.get("paper_id", ""),
                        "chunk_text": text,
                        "label": label,
                    }
                    f.write(json.dumps(record) + "\n")
                    written += 1
                f.flush()
                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"Failed to generate queries for chunk {chunk_id}: {e}")

    if written == 0 and not done_ids:
        raise RuntimeError(
            f"Generated 0 bootstrap records into {out_path}. Check API key/provider logs above."
        )

    logger.info(f"Saved {written} new bootstrap records to {out_path}")
    return written


def build_crag_from_gold_set(
    gold_set_path: str,
    chunk_text_map: dict[str, str],
    out_file: str = "data/crag_from_gold.jsonl",
    allowed_qids: Set[str] | None = None,
) -> int:
    """
    Build leak-free CRAG labels from a gold QA set slice.
    Callers MUST pass `allowed_qids` disjoint from the final evaluation qids.
    """
    gold_path = Path(gold_set_path)
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold set not found: {gold_set_path}")

    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_cids = list(chunk_text_map.keys())
    written = 0

    with open(gold_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            qid = item.get("qid")
            if allowed_qids is not None and qid not in allowed_qids:
                continue
            q = item["question"]
            gold_cids = [c for c in item.get("gold_chunk_ids", []) if c in chunk_text_map]
            if not item.get("answerable", True):
                # Unanswerable query paired against a random chunk -> Incorrect
                if all_cids:
                    cid = all_cids[written % len(all_cids)]
                    fout.write(
                        json.dumps(
                            {"query": q, "chunk_id": cid, "chunk_text": chunk_text_map[cid], "label": "Incorrect"}
                        )
                        + "\n"
                    )
                    written += 1
                continue

            for cid in gold_cids:
                label = "Correct" if len(gold_cids) == 1 else "Ambiguous"
                fout.write(
                    json.dumps(
                        {"query": q, "chunk_id": cid, "chunk_text": chunk_text_map[cid], "label": label}
                    )
                    + "\n"
                )
                written += 1

    logger.info(f"Wrote {written} CRAG records derived from gold set slice to {out_path}")
    return written


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap CRAG 3-class training data.")
    parser.add_argument("--num-chunks", type=int, default=50)
    parser.add_argument("--out-file", default="data/crag_bootstrap.jsonl")
    parser.add_argument("--provider", choices=["nim", "openrouter", "ollama"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--persist-dir", default="chroma_db")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    generate_bootstrap_data(
        num_chunks=args.num_chunks,
        out_file=args.out_file,
        provider=args.provider,
        model=args.model,
        seed=args.seed,
        resume=not args.no_resume,
        persist_dir=args.persist_dir,
    )
