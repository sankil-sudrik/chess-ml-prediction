"""Regression tests: one non-finite validation batch must not poison the epoch metric."""
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.train_sequence import evaluate


class _FlakyModel(nn.Module):
    """Returns normal logits, except for inputs marked with a 1.0 in column 0 -> inf move logits."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3 + 4192)

    def forward(self, positions, white_elo, black_elo):
        out = self.lin(positions)
        move = out[:, 3:]
        bad = positions[:, 0] == 1.0
        move = move.clone()
        move[bad] = float("inf")
        return out[:, :3], move


def _loader(positions, labels):
    n = positions.shape[0]
    ds = TensorDataset(
        positions,
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(n, dtype=torch.long),
        labels,
    )
    return DataLoader(ds, batch_size=64, shuffle=False)


def test_nonfinite_validation_batch_is_skipped_and_counted():
    torch.manual_seed(0)
    # 64 good samples (first batch) + 64 samples whose move logits are inf (second batch)
    good = torch.randn(64, 4) * 0.0 + 0.5
    bad = torch.randn(64, 4)
    bad[:, 0] = 1.0
    positions = torch.cat([good, bad])
    labels = torch.randint(0, 4192, (128,))
    metrics = evaluate(
        _FlakyModel(), _loader(positions, labels), torch.device("cpu"),
        criterion_outcome=nn.CrossEntropyLoss(),
        criterion_move=nn.CrossEntropyLoss(),
        multi_task_lambda=0.5, epoch=1, precision="fp32",
    )
    assert metrics["val_nonfinite_batches"] == 1
    assert math.isfinite(metrics["val_combined_loss"])


def test_all_finite_validation_reports_zero_skipped():
    torch.manual_seed(0)
    positions = torch.randn(64, 4) * 0.0 + 0.5
    labels = torch.randint(0, 4192, (64,))
    metrics = evaluate(
        _FlakyModel(), _loader(positions, labels), torch.device("cpu"),
        criterion_outcome=nn.CrossEntropyLoss(),
        criterion_move=nn.CrossEntropyLoss(),
        multi_task_lambda=0.5, epoch=1, precision="fp32",
    )
    assert metrics["val_nonfinite_batches"] == 0
    assert math.isfinite(metrics["val_combined_loss"])
