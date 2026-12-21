"""
Gold-set QA generator & verification tool (Spec Section 13.1).

Target distribution:
  40% single_hop, 30% multi_hop, 15% comparison, 15% unanswerable

Schema:
  {
    "qid": "q001",
    "question": "...",
    "type": "single_hop" | "multi_hop" | "comparison" | "unanswerable",
    "gold_answer": "...",
    "gold_chunk_ids": ["..."],
    "answerable": true | false,
    "paper_ids": ["..."],
    "verified": false
  }
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Set

sys.path.append(str(Path(__file__).parent.parent))

from src.generation.llm_client import LLMClient
from src.ingestion.indexer import COLLECTION_NAME, _get_client
from src.utils.logger import setup_logger

logger = setup_logger("rags.eval.gold_set")

TYPE_RATIOS = {
    "single_hop": 0.40,
    "multi_hop": 0.30,
    "comparison": 0.15,
    "unanswerable": 0.15,
}

SINGLE_HOP_PROMPT = """Generate ONE factual question that can be fully answered from the passage below, plus a concise gold answer.
Output strict JSON: {{"question": "...", "gold_answer": "..."}}

Passage:
{text}"""

MULTI_HOP_PROMPT = """Generate ONE multi-hop question that requires combining information from BOTH passages below, plus a concise gold answer.
Output strict JSON: {{"question": "...", "gold_answer": "..."}}

Passage A:
{text_a}

Passage B:
{text_b}"""

COMPARISON_PROMPT = """Generate ONE comparison question asking to compare or contrast a concept, method, or finding across the two passages below, plus a concise gold answer.
Output strict JSON: {{"question": "...", "gold_answer": "..."}}

Passage A:
{text_a}

Passage B:
{text_b}"""

UNANSWERABLE_PROMPT = """Given the topic of the passage below, generate ONE plausible, specific technical question in the same field that is NOT answered by the passage (e.g., asking for a missing benchmark number, unmentioned hyperparameter, or unrelated paper detail).
Output strict JSON: {{"question": "..."}}

Passage:
{text}"""


def compute_type_counts(total: int) -> Dict[str, int]:
    """Allocate `total` questions across the 4 spec categories exactly."""
    single = round(total * TYPE_RATIOS["single_hop"])
    multi = round(total * TYPE_RATIOS["multi_hop"])
    comp = round(total * TYPE_RATIOS["comparison"])
    unans = total - single - multi - comp
    return {
        "single_hop": single,
        "multi_hop": multi,
        "comparison": comp,
        "unanswerable": unans,
    }


def _extract_json(text: str) -> dict:
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {raw[:120]}")
    return json.loads(raw[start : end + 1])


def create_disjoint_crag_split(
    gold_set_path: str,
    crag_fraction: float = 0.2,
    seed: int = 42,
    out_dir: str = "eval/gold_set",
) -> Dict[str, List[str]]:
    """
    Split gold-set question IDs into disjoint CRAG-train and final-eval lists
    (Spec Section 18: zero leakage between CRAG training and final eval).
    """
    path = Path(gold_set_path)
    qids = [json.loads(line)["qid"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(qids)

    n_crag = max(1, int(round(len(qids) * crag_fraction))) if len(qids) > 1 else 0
    crag_ids = sorted(qids[:n_crag])
    eval_ids = sorted(qids[n_crag:])
    assert set(crag_ids).isdisjoint(set(eval_ids)), "Leakage detected between CRAG train and eval IDs!"

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crag_train_ids.json").write_text(json.dumps(crag_ids, indent=2), encoding="utf-8")
    (out / "eval_ids.json").write_text(json.dumps(eval_ids, indent=2), encoding="utf-8")
    return {"crag_train_ids": crag_ids, "eval_ids": eval_ids}


def export_verification_sample(
    gold_set_path: str,
    out_path: str = "eval/gold_set/verification_sample.jsonl",
    fraction: float = 0.15,
    seed: int = 42,
) -> int:
    """Export a stratified >=15% sample for manual human verification."""
    items = [
        json.loads(line)
        for line in Path(gold_set_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_type: Dict[str, List[dict]] = {}
    for item in items:
        by_type.setdefault(item["type"], []).append(item)

    rng = random.Random(seed)
    sample: List[dict] = []
    for qtype, group in sorted(by_type.items()):
        k = max(1, int(round(len(group) * fraction)))
        sample.extend(rng.sample(group, min(k, len(group))))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in sample:
            f.write(json.dumps(item) + "\n")
    logger.info(f"Exported {len(sample)} items for manual verification -> {out}")
    return len(sample)


def generate_gold_set(
    total: int = 250,
    out_file: str = "eval/gold_set/gold_qa.jsonl",
    persist_dir: str = "chroma_db",
    provider: str | None = None,
    model: str | None = None,
    seed: int = 42,
) -> int:
    """Generate a stratified gold QA set from the ingested ChromaDB corpus."""
    client = _get_client(persist_dir)
    collection = client.get_collection(COLLECTION_NAME)
    stored = collection.get(include=["documents", "metadatas"])
    ids = stored["ids"]
    docs = stored["documents"]
    metas = stored["metadatas"]

    chunks = [
        {"chunk_id": cid, "text": doc, "paper_id": (meta or {}).get("paper_id", "")}
        for cid, doc, meta in zip(ids, docs, metas)
        if not (meta or {}).get("is_parent", False) and doc
    ]
    if len(chunks) < 2:
        raise RuntimeError("Need at least 2 child chunks in ChromaDB to generate a gold set.")

    counts = compute_type_counts(total)
    rng = random.Random(seed)
    llm = LLMClient(provider=provider, model=model)
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_questions: Set[str] = set()
    records: List[dict] = []
    qid_num = 1

    with open(out_path, "w", encoding="utf-8") as f:
        for qtype, target in counts.items():
            for _ in range(target):
                try:
                    if qtype == "single_hop":
                        c = rng.choice(chunks)
                        resp = llm.generate("Return strict JSON only.", SINGLE_HOP_PROMPT.format(text=c["text"]))
                        data = _extract_json(resp.text)
                        rec = {
                            "qid": f"q{qid_num:03d}",
                            "question": data["question"].strip(),
                            "type": "single_hop",
                            "gold_answer": data["gold_answer"].strip(),
                            "gold_chunk_ids": [c["chunk_id"]],
                            "answerable": True,
                            "paper_ids": [c["paper_id"]],
                            "verified": False,
                        }
                    elif qtype in {"multi_hop", "comparison"}:
                        ca, cb = rng.sample(chunks, 2)
                        tmpl = MULTI_HOP_PROMPT if qtype == "multi_hop" else COMPARISON_PROMPT
                        resp = llm.generate(
                            "Return strict JSON only.",
                            tmpl.format(text_a=ca["text"], text_b=cb["text"]),
                        )
                        data = _extract_json(resp.text)
                        rec = {
                            "qid": f"q{qid_num:03d}",
                            "question": data["question"].strip(),
                            "type": qtype,
                            "gold_answer": data["gold_answer"].strip(),
                            "gold_chunk_ids": [ca["chunk_id"], cb["chunk_id"]],
                            "answerable": True,
                            "paper_ids": sorted({ca["paper_id"], cb["paper_id"]}),
                            "verified": False,
                        }
                    else:
                        c = rng.choice(chunks)
                        resp = llm.generate("Return strict JSON only.", UNANSWERABLE_PROMPT.format(text=c["text"]))
                        data = _extract_json(resp.text)
                        rec = {
                            "qid": f"q{qid_num:03d}",
                            "question": data["question"].strip(),
                            "type": "unanswerable",
                            "gold_answer": "",
                            "gold_chunk_ids": [],
                            "answerable": False,
                            "paper_ids": [c["paper_id"]],
                            "verified": False,
                        }

                    norm_q = rec["question"].lower()
                    if norm_q in seen_questions:
                        continue
                    seen_questions.add(norm_q)
                    records.append(rec)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    qid_num += 1
                except Exception as e:
                    logger.warning(f"Skipped {qtype} candidate due to error: {e}")

    logger.info(f"Generated {len(records)} gold QA items -> {out_path}")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or split the RAGS gold QA set.")
    parser.add_argument("--total", type=int, default=250)
    parser.add_argument("--out-file", default="eval/gold_set/gold_qa.jsonl")
    parser.add_argument("--persist-dir", default="chroma_db")
    parser.add_argument("--provider", choices=["nim", "openrouter", "ollama"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-verification-sample", action="store_true")
    parser.add_argument("--split-crag", action="store_true")
    args = parser.parse_args()

    if args.export_verification_sample:
        export_verification_sample(args.out_file, seed=args.seed)
        return
    if args.split_crag:
        split = create_disjoint_crag_split(args.out_file, seed=args.seed)
        print(json.dumps({k: len(v) for k, v in split.items()}, indent=2))
        return

    generate_gold_set(
        total=args.total,
        out_file=args.out_file,
        persist_dir=args.persist_dir,
        provider=args.provider,
        model=args.model,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
