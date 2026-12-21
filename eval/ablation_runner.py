"""
Single-codebase ablation runner (Spec Section 13 & AGENTS.md Rules 8–9).

Drives RAGPipeline strictly via YAML flag presets in config/variants/*.yaml.
Never forks pipeline logic. Hard-asserts use_query_rewrite is False during
gold-set evaluation (Rule 9).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

sys.path.append(str(Path(__file__).parent.parent))

from eval.gpt4_judge import run_pairwise_judge
from eval.metrics import (
    hallucination_rate,
    latency_percentiles,
    mrr,
    ndcg_at_k,
    recall_at_k,
    unanswerable_trap_rate,
)
from src.generation.hallucination_filter import HallucinationFilter
from src.pipeline import RAGPipeline
from src.utils.logger import setup_logger

logger = setup_logger("rags.eval.ablation")

VARIANTS_DIR = Path("config/variants")


def load_variant_config(variant_name: str, variants_dir: Path = VARIANTS_DIR) -> Dict:
    path = variants_dir / f"{variant_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Variant config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    flags = cfg.get("flags", {}) or {}
    # Standing Rule 9 / Spec Section 7.1
    if flags.get("use_query_rewrite", False):
        raise ValueError(
            f"Variant '{variant_name}' has use_query_rewrite=True. "
            f"Query rewriting MUST stay False during gold-set evaluation (AGENTS.md Rule 9)."
        )
    return cfg


def load_gold_set(gold_set_path: str, limit: Optional[int] = None) -> List[Dict]:
    path = Path(gold_set_path)
    if not path.exists():
        raise FileNotFoundError(f"Gold set not found: {gold_set_path}")
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        items = items[:limit]
    if not items:
        raise ValueError(f"Gold set '{gold_set_path}' is empty.")
    return items


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _fmt_metric(val) -> str:
    if val is None or isinstance(val, str):
        return "not_yet_measured"
    return f"{val:.4f}"


def render_ablation_report(
    summary: Dict,
    variants: List[str],
    command: str,
) -> str:
    """Render Markdown ablation table matching Spec Section 13.4."""
    lines = [
        "# RAGS Ablation Report",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp']}`",
        f"- **Git SHA:** `{summary['git_sha']}`",
        f"- **Gold set:** `{summary['gold_set_path']}` ({summary['num_questions']} questions, sha256=`{summary['gold_set_sha256'][:12]}`)",
        f"- **Reproduction command:** `{command}`",
        "",
        "| Variant | Recall@10 | MRR | nDCG@10 | Relevance win-rate vs naive | Hallucination rate | Unanswerable abstention | p50 latency (s) | p95 latency (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        m = summary["variants"][v]
        win = "—" if v == "naive" else _fmt_metric(m.get("relevance_win_rate_vs_naive"))
        trap = m.get("unanswerable_trap", {}).get("abstention_rate")
        lines.append(
            f"| {v} | {_fmt_metric(m.get('recall_at_10'))} | {_fmt_metric(m.get('mrr'))} | "
            f"{_fmt_metric(m.get('ndcg_at_10'))} | {win} | {_fmt_metric(m.get('hallucination_rate'))} | "
            f"{_fmt_metric(trap)} | {_fmt_metric(m.get('latency_p50_sec'))} | {_fmt_metric(m.get('latency_p95_sec'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_ablation(
    gold_set_path: str,
    variants: List[str],
    out_dir: Optional[str] = None,
    persist_dir: str = "chroma_db",
    crag_model_path: str = "models/crag_evaluator",
    skip_judge: bool = False,
    skip_nli: bool = False,
    judge_provider: str = "openrouter",
    judge_model: str = "openai/gpt-4o",
    limit: Optional[int] = None,
    pipeline_factory: Optional[Callable[[Dict], RAGPipeline]] = None,
    nli_filter: Optional[HallucinationFilter] = None,
    judge_fn: Optional[Callable] = None,
    variants_dir: Path = VARIANTS_DIR,
) -> Path:
    items = load_gold_set(gold_set_path, limit=limit)
    gold_sha = _sha256_file(Path(gold_set_path))

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(out_dir) if out_dir else Path("eval/runs") / ts
    run_dir.mkdir(parents=True, exist_ok=True)

    if nli_filter is None and not skip_nli:
        nli_filter = HallucinationFilter(strip_unsupported=False, strict=True)

    all_preds: Dict[str, List[Dict]] = {}
    variant_metrics: Dict[str, Dict] = {}
    variant_configs: Dict[str, Dict] = {}

    for vname in variants:
        vcfg = load_variant_config(vname, variants_dir=variants_dir)
        variant_configs[vname] = vcfg
        flags = dict(vcfg["flags"])

        if pipeline_factory is not None:
            pipeline = pipeline_factory(flags)
        else:
            pipeline = RAGPipeline(
                **flags,
                persist_dir=persist_dir,
                crag_model_path=crag_model_path,
                crag_strict=flags.get("use_crag", False),
                nli_strict=flags.get("use_nli_filter", False),
            )
            pipeline.load_index(persist_dir)

        if flags.get("use_crag", False) and not getattr(getattr(pipeline, "crag_evaluator", None), "loaded", False):
            raise RuntimeError(
                f"Variant '{vname}' requires a loaded CRAG model at '{crag_model_path}'. "
                f"Refusing to run with silent fallback."
            )

        preds: List[Dict] = []
        answerable_recalls: List[float] = []
        answerable_ndcgs: List[float] = []
        answerable_ret: List[List[str]] = []
        answerable_gold: List[List[str]] = []
        latencies: List[float] = []
        nli_rates: List[float] = []

        pred_path = run_dir / f"predictions_{vname}.jsonl"
        with open(pred_path, "w", encoding="utf-8") as fout:
            for item in items:
                t0 = time.perf_counter()
                resp = pipeline.query(item["question"], history=None)
                dt = time.perf_counter() - t0
                latencies.append(dt)

                retrieved_ids = [str(s.get("chunk_id", "")) for s in (resp.sources or []) if s.get("chunk_id")]
                gold_ids = list(item.get("gold_chunk_ids", []))
                answerable = bool(item.get("answerable", True))

                if answerable and gold_ids:
                    answerable_recalls.append(recall_at_k(retrieved_ids, gold_ids, k=10))
                    answerable_ndcgs.append(ndcg_at_k(retrieved_ids, gold_ids, k=10))
                    answerable_ret.append(retrieved_ids)
                    answerable_gold.append(gold_ids)

                # Uniform NLI audit across ALL variants (apples-to-apples)
                nli_rate = None
                if not skip_nli and nli_filter is not None:
                    nli_res = nli_filter.verify_answer(resp.answer, resp.sources)
                    if nli_res.skipped_reason is None and nli_res.total_sentences > 0:
                        nli_rate = nli_res.hallucination_rate
                        nli_rates.append(nli_rate)

                rec = {
                    "qid": item["qid"],
                    "type": item.get("type"),
                    "answerable": answerable,
                    "question": item["question"],
                    "gold_answer": item.get("gold_answer", ""),
                    "gold_chunk_ids": gold_ids,
                    "retrieved_chunk_ids": retrieved_ids,
                    "answer": resp.answer,
                    "confidence_flag": resp.confidence_flag,
                    "latency_sec": round(dt, 4),
                    "nli_hallucination_rate": round(nli_rate, 4) if nli_rate is not None else None,
                    "pipeline_context": resp.pipeline_context,
                }
                preds.append(rec)
                fout.write(json.dumps(rec) + "\n")

        all_preds[vname] = preds
        lat = latency_percentiles(latencies)
        variant_metrics[vname] = {
            "recall_at_10": round(sum(answerable_recalls) / len(answerable_recalls), 4) if answerable_recalls else None,
            "mrr": round(mrr(answerable_ret, answerable_gold), 4) if answerable_ret else None,
            "ndcg_at_10": round(sum(answerable_ndcgs) / len(answerable_ndcgs), 4) if answerable_ndcgs else None,
            "hallucination_rate": round(hallucination_rate(nli_rates), 4) if (not skip_nli and nli_rates) else "not_yet_measured",
            "unanswerable_trap": unanswerable_trap_rate(preds),
            "latency_p50_sec": lat["p50"],
            "latency_p95_sec": lat["p95"],
            "relevance_win_rate_vs_naive": "not_yet_measured",
        }

    judge_results = {}
    if not skip_judge and "naive" in all_preds:
        naive_by_qid = {r["qid"]: r for r in all_preds["naive"]}
        for vname in variants:
            if vname == "naive":
                continue
            pair_items = [
                {
                    "qid": r["qid"],
                    "question": r["question"],
                    "gold_answer": r["gold_answer"],
                    "baseline_answer": naive_by_qid[r["qid"]]["answer"],
                    "candidate_answer": r["answer"],
                }
                for r in all_preds[vname]
                if r["answerable"] and r["qid"] in naive_by_qid
            ]
            jfunc = judge_fn or run_pairwise_judge
            jres = jfunc(
                pair_items,
                baseline_name="naive",
                candidate_name=vname,
                provider=judge_provider,
                model=judge_model,
            )
            judge_results[f"{vname}_vs_naive"] = jres
            if jres.get("win_rate") is not None:
                variant_metrics[vname]["relevance_win_rate_vs_naive"] = jres["win_rate"]

        (run_dir / "judge_verdicts.jsonl").write_text(
            "\n".join(json.dumps({"comparison": k, **v}) for k, v in judge_results.items()) + "\n",
            encoding="utf-8",
        )

    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "gold_set_path": gold_set_path,
        "gold_set_sha256": gold_sha,
        "num_questions": len(items),
        "variants": variant_configs,
        "skip_nli": skip_nli,
        "skip_judge": skip_judge,
        "judge_provider": None if skip_judge else judge_provider,
        "judge_model": None if skip_judge else judge_model,
    }
    (run_dir / "config_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    summary = {
        "timestamp": snapshot["timestamp"],
        "git_sha": snapshot["git_sha"],
        "gold_set_path": gold_set_path,
        "gold_set_sha256": gold_sha,
        "num_questions": len(items),
        "variants": variant_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cmd = f"python eval/ablation_runner.py --gold-set {gold_set_path} --variants {' '.join(variants)}"
    report = render_ablation_report(summary, variants, cmd)
    (run_dir / "ablation_report.md").write_text(report, encoding="utf-8")

    logger.info(f"Ablation run complete -> {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run flag-driven RAGPipeline ablations.")
    parser.add_argument("--gold-set", default="eval/gold_set/gold_qa.jsonl")
    parser.add_argument("--variants", nargs="+", default=["naive", "partial", "full"])
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--persist-dir", default="chroma_db")
    parser.add_argument("--crag-model", default="models/crag_evaluator")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--skip-nli", action="store_true")
    parser.add_argument("--judge-provider", choices=["nim", "openrouter", "ollama"], default="openrouter")
    parser.add_argument("--judge-model", default="openai/gpt-4o")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    run_dir = run_ablation(
        gold_set_path=args.gold_set,
        variants=args.variants,
        out_dir=args.out_dir,
        persist_dir=args.persist_dir,
        crag_model_path=args.crag_model,
        skip_judge=args.skip_judge,
        skip_nli=args.skip_nli,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        limit=args.limit,
    )
    print(f"Wrote ablation report to: {run_dir / 'ablation_report.md'}")


if __name__ == "__main__":
    main()
