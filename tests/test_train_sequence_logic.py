"""Tests for the updated training script logic in src/models/train_sequence.py"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from src.models.train_sequence import evaluate


def test_evaluate_returns_val_loss_and_metrics():
    """Test that evaluate() returns expected metrics with 5-tuple dataset."""
    batch_size = 2
    # Create 5-tuple dataset: positions, white_elo, black_elo, label, move_label
    positions = torch.randn(batch_size, 8, 8, 18).float()
    white_elo = torch.tensor([1500.0, 1600.0])
    black_elo = torch.tensor([1550.0, 1580.0])
    labels = torch.tensor([0, 2])
    move_labels = torch.tensor([731, 425])  # valid move IDs

    dataset = TensorDataset(positions, white_elo, black_elo, labels, move_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Dummy model that returns zero logits for both outcome and move heads
    class DummyModel(nn.Module):
        def __init__(self, num_move_actions: int = 4192):
            super().__init__()
            self.num_move_actions = num_move_actions

        def forward(self, pos, w, b):
            batch_size = pos.shape[0]
            logits_outcome = torch.zeros(batch_size, 3)
            logits_move = torch.zeros(batch_size, self.num_move_actions)
            return logits_outcome, logits_move

    model = DummyModel()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)
    device = torch.device('cpu')

    metrics = evaluate(
        model, loader, device,
        criterion_outcome=criterion,
        criterion_move=criterion_move,
        epoch=0
    )

    # Ensure required keys exist
    assert "val_loss" in metrics
    assert isinstance(metrics["val_loss"], float)
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert "per_class_recall" in metrics
    assert "confusion_matrix" in metrics
    # With zero logits, predictions are class 0; accuracy should be 0.5 (one correct out of two)
    assert metrics["accuracy"] == 0.5


def test_evaluate_handles_negative_move_labels():
    """Test that -1 move labels are excluded from move metrics."""
    batch_size = 2
    positions = torch.randn(batch_size, 8, 8, 18).float()
    white_elo = torch.tensor([1500.0, 1500.0])
    black_elo = torch.tensor([1500.0, 1500.0])
    labels = torch.tensor([1, 0])
    move_labels = torch.tensor([731, -1])  # one valid, one invalid move ID

    dataset = TensorDataset(positions, white_elo, black_elo, labels, move_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    class DummyModel(nn.Module):
        def __init__(self, num_move_actions: int = 4192):
            super().__init__()
            self.num_move_actions = num_move_actions

        def forward(self, pos, w, b):
            batch_size = pos.shape[0]
            logits_outcome = torch.zeros(batch_size, 3)
            logits_move = torch.zeros(batch_size, self.num_move_actions)
            return logits_outcome, logits_move

    model = DummyModel()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)
    device = torch.device('cpu')

    metrics = evaluate(
        model, loader, device,
        criterion_outcome=criterion,
        criterion_move=criterion_move,
        epoch=0
    )

    # Should have computed move metrics for 1 valid sample only
    assert "move_valid_count" in metrics
    assert metrics["move_valid_count"] == 1


def test_evaluate_without_move_criterion():
    """Test that evaluate() works without criterion_move (outcome-only mode)."""
    batch_size = 2
    positions = torch.randn(batch_size, 8, 8, 18).float()
    white_elo = torch.tensor([1500.0, 1500.0])
    black_elo = torch.tensor([1500.0, 1500.0])
    labels = torch.tensor([1, 0])
    move_labels = torch.tensor([-1, -1])  # all invalid

    dataset = TensorDataset(positions, white_elo, black_elo, labels, move_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    class DummyModel(nn.Module):
        def __init__(self, num_move_actions: int = 4192):
            super().__init__()
            self.num_move_actions = num_move_actions

        def forward(self, pos, w, b):
            batch_size = pos.shape[0]
            logits_outcome = torch.zeros(batch_size, 3)
            logits_move = torch.zeros(batch_size, self.num_move_actions)
            return logits_outcome, logits_move

    model = DummyModel()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    device = torch.device('cpu')

    metrics = evaluate(
        model, loader, device,
        criterion_outcome=criterion,
        criterion_move=None,
        epoch=0
    )

    assert "val_loss" in metrics
    assert "accuracy" in metrics
    # Move metrics should be NaN when criterion_move is None
    assert np.isnan(metrics["move_top1_accuracy"])