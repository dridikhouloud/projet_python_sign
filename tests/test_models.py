# tests/test_models.py
import torch
from src.models.architecture import SimpleCNN

def test_model_forward():
    model = SimpleCNN(num_classes=10)

    dummy_input = torch.randn(1, 3, 64, 64)
    output = model(dummy_input)

    assert output.shape == (1, 10)
