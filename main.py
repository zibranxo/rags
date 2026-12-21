"""
CLI entrypoint for RAGS (Spec Section 12).

Subcommands:
  ingest   Ingest PDF corpus into ChromaDB + BM25.
  query    Run a single query (auto-loads persisted ChromaDB index).
  chat     Interactive multi-turn REPL with /reset, /stats, /switch, /ingest, /help, /quit.
  stats    Print index statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from src.pipeline import RAGPipeline


def add_pipeline_flags(parser: argparse.ArgumentParser) -> None:
    """Attach flags mapping 1:1 to RAGPipeline constructor arguments."""
    parser.add_argument("--provider", choices=["nim", "openrouter", "ollama"], default=None, help="LLM provider")
    parser.add_argument("--model", default=None, help="Specific model name")
    parser.add_argument("--persist-dir", default="chroma_db", help="ChromaDB persistence directory")
    parser.add_argument("--crag-model", default="models/crag_evaluator", help="Path to trained CRAG model")

    # Feature toggles (single-codebase ablation flags)
    parser.add_argument("--use-hyde", action="store_true", help="Enable HyDE")
    parser.add_argument("--no-hyde", action="store_true", help="Disable HyDE")
    parser.add_argument("--use-rerank", action="store_true", help="Enable reranker + MMR + compression")
    parser.add_argument("--no-rerank", action="store_true", help="Disable reranker")
    parser.add_argument("--use-crag", action="store_true", help="Enable CRAG self-correction")
    parser.add_argument("--no-crag", action="store_true", help="Disable CRAG")
    parser.add_argument("--use-decomposition", action="store_true", help="Enable multi-hop decomposition")
    parser.add_argument("--no-decomposition", action="store_true", help="Disable decomposition")
    parser.add_argument("--use-nli", action="store_true", help="Enable post-hoc NLI hallucination filter")
    parser.add_argument("--no-nli", action="store_true", help="Disable NLI hallucination filter")
    parser.add_argument("--use-rewrite", action="store_true", help="Enable conversational query rewriting")
    parser.add_argument("--no-rewrite", action="store_true", help="Disable query rewriting")
    parser.add_argument("--no-hybrid", action="store_true", help="Dense-only retrieval (disable BM25/RRF)")
    parser.add_argument("--fixed-chunks", action="store_true", help="Use fixed-size chunking instead of semantic")


def _resolve_flag(use_flag: bool, no_flag: bool, default: bool) -> bool:
    if no_flag:
        return False
    if use_flag:
        return True
    return default


def build_pipeline_from_args(args: argparse.Namespace, is_chat: bool = False) -> RAGPipeline:
    """Construct RAGPipeline directly from parsed CLI flags."""
    return RAGPipeline(
        llm_provider=getattr(args, "provider", None) or "nim",
        llm_model=getattr(args, "model", None),
        persist_dir=getattr(args, "persist_dir", "chroma_db"),
        crag_model_path=getattr(args, "crag_model", "models/crag_evaluator"),
        use_hyde=_resolve_flag(getattr(args, "use_hyde", False), getattr(args, "no_hyde", False), False),
        use_reranker=_resolve_flag(getattr(args, "use_rerank", False), getattr(args, "no_rerank", False), False),
        use_crag=_resolve_flag(getattr(args, "use_crag", False), getattr(args, "no_crag", False), False),
        use_decomposition=_resolve_flag(
            getattr(args, "use_decomposition", False),
            getattr(args, "no_decomposition", False),
            False,
        ),
        use_nli_filter=_resolve_flag(getattr(args, "use_nli", False), getattr(args, "no_nli", False), False),
        use_query_rewrite=_resolve_flag(
            getattr(args, "use_rewrite", False),
            getattr(args, "no_rewrite", False),
            is_chat,
        ),
        use_hybrid=not getattr(args, "no_hybrid", False),
        use_semantic_chunking=not getattr(args, "fixed_chunks", False),
    )


CHAT_HELP = """In-chat commands:
  /reset                     Clear conversation history
  /stats                     Show index statistics
  /switch <provider> [model] Switch LLM provider/model mid-conversation
  /ingest <path>             Ingest PDFs from path
  /help                      Show this help message
  /quit                      Exit chat"""


def handle_chat_command(
    raw_input: str,
    pipeline: RAGPipeline,
    history: List[Dict[str, str]],
) -> Optional[str]:
    """
    Execute a slash command inside chat mode.
    Returns:
      "quit" if the session should exit,
      output string if handled as a command,
      None if input is a regular user query.
    """
    text = raw_input.strip()
    if not text.startswith("/"):
        return None

    parts = text.split()
    cmd = parts[0].lower()

    if cmd == "/quit":
        return "quit"
    if cmd == "/help":
        return CHAT_HELP
    if cmd == "/reset":
        history.clear()
        return "Conversation history cleared."
    if cmd == "/stats":
        return json.dumps(pipeline.stats(), indent=2)
    if cmd == "/switch":
        if len(parts) < 2:
            return "Usage: /switch <provider> [model]"
        provider = parts[1].lower()
        if provider not in {"nim", "openrouter", "ollama"}:
            return f"Unknown provider '{provider}'. Choose from: nim, openrouter, ollama."
        model = parts[2] if len(parts) >= 3 else None
        pipeline.switch_llm(provider, model)
        return f"Switched LLM to {provider}" + (f" ({model})" if model else "")
    if cmd == "/ingest":
        if len(parts) < 2:
            return "Usage: /ingest <pdf_dir>"
        target = " ".join(parts[1:])
        pipeline.ingest(pdf_dir=target, rebuild_index=False)
        return json.dumps(pipeline.stats(), indent=2)

    return f"Unknown command: {cmd}. Type /help for available commands."


def run_chat_loop(pipeline: RAGPipeline) -> None:
    """Interactive multi-turn chat REPL."""
    history: List[Dict[str, str]] = []
    print("RAGS interactive chat ready. Type /help for commands or /quit to exit.")
    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue

        cmd_result = handle_chat_command(user_input, pipeline, history)
        if cmd_result == "quit":
            print("Goodbye.")
            break
        if cmd_result is not None:
            print(cmd_result)
            continue

        response = pipeline.query(user_input, history=history)
        print("\n" + response.format_with_sources())
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": response.answer})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAGS - Retrieval Augmentation System")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDF corpus")
    ingest_parser.add_argument("--pdf", default="data/pdfs", help="PDF directory")
    ingest_parser.add_argument("--rebuild", action="store_true", help="Rebuild index")
    add_pipeline_flags(ingest_parser)

    # Query command
    query_parser = subparsers.add_parser("query", help="Run a single query against the index")
    query_parser.add_argument("question", help="Question to ask")
    add_pipeline_flags(query_parser)

    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Start interactive multi-turn chat")
    add_pipeline_flags(chat_parser)

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show index statistics")
    stats_parser.add_argument("--persist-dir", default="chroma_db", help="ChromaDB persistence directory")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    if args.command == "ingest":
        pipeline = build_pipeline_from_args(args, is_chat=False)
        print(f"Ingesting PDFs from {args.pdf}...")
        pipeline.ingest(pdf_dir=args.pdf, rebuild_index=args.rebuild)
        print(json.dumps(pipeline.stats(), indent=2))
        return 0

    if args.command == "stats":
        pipeline = RAGPipeline(persist_dir=args.persist_dir)
        if Path(args.persist_dir).exists():
            try:
                pipeline.load_index(args.persist_dir)
            except RuntimeError as e:
                print(json.dumps({"status": "not_ingested", "detail": str(e)}, indent=2))
                return 0
        print(json.dumps(pipeline.stats(), indent=2))
        return 0

    is_chat = args.command == "chat"
    pipeline = build_pipeline_from_args(args, is_chat=is_chat)
    pipeline.load_index(args.persist_dir)

    if args.command == "query":
        print(f"Querying: {args.question}")
        response = pipeline.query(args.question)
        print("\n" + response.format_with_sources())
        return 0

    if args.command == "chat":
        run_chat_loop(pipeline)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
