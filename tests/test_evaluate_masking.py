"""Regression test: evaluate() must handle batches with invalid (-1) move labels."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.train_sequence import evaluate


class _TinyModel(nn.Module):
    """Returns fixed-shape logits: outcome (B,3) and move (B,4192)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3 + 4192)

    def forward(self, positions, white_elo, black_elo):
        out = self.lin(positions)
        return out[:, :3], out[:, 3:]


def _loader(move_labels):
    n = move_labels.shape[0]
    positions = torch.randn(n, 4)
    white = torch.zeros(n)
    black = torch.zeros(n)
    outcome = torch.zeros(n, dtype=torch.long)
    ds = TensorDataset(positions, white, black, outcome, move_labels)
    return DataLoader(ds, batch_size=64, shuffle=False)


def test_evaluate_mixed_invalid_move_labels_does_not_crash():
    torch.manual_seed(0)
    labels = torch.randint(0, 4192, (64,))
    labels[:3] = -1  # 3 invalid moves in the batch -> was the crash case
    metrics = evaluate(
        _TinyModel(), _loader(labels), torch.device("cpu"),
        criterion_outcome=nn.CrossEntropyLoss(),
        criterion_move=nn.CrossEntropyLoss(),
        multi_task_lambda=0.5, epoch=1, precision="fp32",
    )
    assert metrics is not None


def test_evaluate_all_invalid_move_labels_does_not_crash():
    labels = torch.full((64,), -1, dtype=torch.long)
    metrics = evaluate(
        _TinyModel(), _loader(labels), torch.device("cpu"),
        criterion_outcome=nn.CrossEntropyLoss(),
        criterion_move=nn.CrossEntropyLoss(),
        multi_task_lambda=0.5, epoch=1, precision="fp32",
    )
    assert metrics is not None
