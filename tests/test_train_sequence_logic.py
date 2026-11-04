"""Tests for the updated training script logic in src/models/train_sequence.py"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.train_sequence import evaluate


def test_evaluate_returns_val_loss_and_metrics():
    # Create a tiny synthetic dataset: positions (batch, 8,8,18), white_elo, black_elo, label
    batch_size = 2
    positions = torch.randn(batch_size, 8, 8, 18).float()
    white_elo = torch.tensor([1500.0, 1600.0])
    black_elo = torch.tensor([1550.0, 1580.0])
    labels = torch.tensor([0, 2])  # two classes out of 0,1,2

    dataset = TensorDataset(positions, white_elo, black_elo, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Dummy model that returns zero logits (shape batch x 3)
    class DummyModel(nn.Module):
        def forward(self, pos, w, b):
            return torch.zeros(pos.shape[0], 3)

    model = DummyModel()
    criterion = nn.CrossEntropyLoss()
    device = torch.device('cpu')

    metrics = evaluate(model, loader, device, criterion)
    # Ensure required keys exist
    assert "val_loss" in metrics
    assert isinstance(metrics["val_loss"], float)
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert "per_class_recall" in metrics
    assert "confusion_matrix" in metrics
    # With zero logits, predictions are class 0; accuracy should be 0.5 (one correct out of two)
    assert metrics["accuracy"] == 0.5
