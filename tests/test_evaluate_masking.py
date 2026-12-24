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


class _FixedMoveModel(nn.Module):
    """Ranks moves 0, 1, 2, 3, 4, 5 ... in that order for every input."""

    def forward(self, positions, white_elo, black_elo):
        n = positions.shape[0]
        return torch.zeros(n, 3), -torch.arange(4192).float().repeat(n, 1)


def test_move_accuracy_is_a_fraction_of_valid_moves():
    # 100 positions -> batches of 64 and 36, so batches have unequal sizes.
    # 90 valid labels: 45 are rank 1, 18 are rank 3, 9 are rank 5, 18 are wrong.
    labels = torch.tensor([0] * 45 + [2] * 18 + [4] * 9 + [100] * 18 + [-1] * 10)
    metrics = evaluate(
        _FixedMoveModel(), _loader(labels), torch.device("cpu"),
        criterion_outcome=nn.CrossEntropyLoss(),
        criterion_move=nn.CrossEntropyLoss(),
        multi_task_lambda=0.5, epoch=1, precision="fp32",
    )
    assert metrics["move_valid_count"] == 90
    assert abs(metrics["move_top1_accuracy"] - 45 / 90) < 1e-9
    assert abs(metrics["move_top3_accuracy"] - 63 / 90) < 1e-9
    assert abs(metrics["move_top5_accuracy"] - 72 / 90) < 1e-9
