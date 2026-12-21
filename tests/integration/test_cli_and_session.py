from unittest.mock import MagicMock, patch

from main import build_parser, build_pipeline_from_args, handle_chat_command
from src.pipeline import RAGPipeline


def test_cli_flags_map_1_to_1_to_pipeline():
    parser = build_parser()
    args = parser.parse_args(
        [
            "query",
            "How does attention work?",
            "--provider",
            "ollama",
            "--model",
            "llama3.2",
            "--use-hyde",
            "--use-rerank",
            "--use-crag",
            "--use-nli",
            "--use-decomposition",
            "--no-rewrite",
            "--no-hybrid",
            "--fixed-chunks",
        ]
    )
    with patch("src.crag.evaluator_model.CRAGEvaluator"):
        pipeline = build_pipeline_from_args(args, is_chat=False)

    assert pipeline.llm_provider == "ollama"
    assert pipeline.llm_model == "llama3.2"
    assert pipeline.use_hyde is True
    assert pipeline.use_reranker is True
    assert pipeline.use_crag is True
    assert pipeline.use_nli_filter is True
    assert pipeline.use_decomposition is True
    assert pipeline.use_query_rewrite is False
    assert pipeline.use_hybrid is False
    assert pipeline.use_semantic_chunking is False


def test_chat_switch_preserves_conversation_history():
    pipeline = MagicMock(spec=RAGPipeline)
    history = [
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "Retrieval-Augmented Generation [c1]."},
    ]

    msg = handle_chat_command("/switch openrouter openai/gpt-4o", pipeline, history)
    pipeline.switch_llm.assert_called_once_with("openrouter", "openai/gpt-4o")
    assert "openrouter" in msg
    assert len(history) == 2


def test_chat_reset_clears_history():
    pipeline = MagicMock(spec=RAGPipeline)
    history = [{"role": "user", "content": "Hi"}]
    msg = handle_chat_command("/reset", pipeline, history)
    assert history == []
    assert "cleared" in msg.lower()


def test_chat_quit_and_regular_query():
    pipeline = MagicMock(spec=RAGPipeline)
    history = []
    assert handle_chat_command("/quit", pipeline, history) == "quit"
    assert handle_chat_command("regular question", pipeline, history) is None


def test_chat_stats_returns_json():
    pipeline = MagicMock(spec=RAGPipeline)
    pipeline.stats.return_value = {"chunk_count": 42}
    out = handle_chat_command("/stats", pipeline, [])
    assert '"chunk_count": 42' in out
