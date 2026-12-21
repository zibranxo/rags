import pytest
import torch
from unittest.mock import patch, MagicMock
from src.crag.evaluator_model import CRAGEvaluator

@patch("src.crag.evaluator_model.AutoTokenizer")
@patch("src.crag.evaluator_model.AutoModelForSequenceClassification")
def test_crag_evaluator_loaded(mock_model_class, mock_tokenizer_class):
    mock_model = MagicMock()
    mock_model_class.from_pretrained.return_value = mock_model
    # Ensure .to(device) returns the mock itself
    mock_model.to.return_value = mock_model
    
    mock_tokenizer = MagicMock()
    mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
    
    # Mock tokenization return
    mock_inputs = {"input_ids": torch.tensor([[1, 2, 3]])}
    # Create a mock that has a .to() method
    mock_inputs_magic = MagicMock()
    mock_inputs_magic.to.return_value = mock_inputs
    mock_tokenizer.return_value = mock_inputs_magic
    
    evaluator = CRAGEvaluator(model_path="dummy/path")
    assert evaluator.loaded is True
    
    # Mock model prediction (0 = Correct, 1 = Ambiguous, 2 = Incorrect)
    # Return logits where index 1 is highest
    mock_outputs = MagicMock()
    mock_outputs.logits = torch.tensor([[-1.0, 5.0, 0.0]])
    mock_model.return_value = mock_outputs
    
    result = evaluator.evaluate("query", "chunk text")
    assert result == "Ambiguous"

@patch("src.crag.evaluator_model.AutoTokenizer")
@patch("src.crag.evaluator_model.AutoModelForSequenceClassification")
def test_crag_evaluator_fallback(mock_model_class, mock_tokenizer_class):
    # Simulate loading failure
    mock_tokenizer_class.from_pretrained.side_effect = Exception("Model not found")
    
    evaluator = CRAGEvaluator(model_path="invalid/path")
    assert evaluator.loaded is False
    
    # If not loaded, should silently fallback to "Correct"
    result = evaluator.evaluate("query", "chunk text")
    assert result == "Correct"
