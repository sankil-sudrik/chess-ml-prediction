"""
train_outcome.py
================
Reproducible training script for the Chess Outcome CNN model.
- Trains on train_positions.npz
- Evaluates on val_positions.npz
- Strictly never loads or evaluates test_positions.npz
- Saves checkpoints based on lowest validation loss (or highest accuracy)
- Outputs config.json, metrics.csv, and training curves plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.models.outcome_model import ChessOutcomeCNN


def set_seed(seed: int) -> None:
    """Set random seed across all libraries for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ChessPositionDataset(Dataset):
    """
    PyTorch Dataset loading position tensors and outcome labels from an NPZ archive.
    Tensors are stored in (N, 8, 8, 18) uint8 format on disk and converted to
    (18, 8, 8) float32 at retrieval.
    """

    def __init__(self, npz_path: str | Path):
        path = Path(npz_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset archive not found: {path}")

        with np.load(path) as data:
            if "tensors" not in data or "outcomes" not in data:
                raise KeyError(f"Archive {path} missing required 'tensors' or 'outcomes' arrays.")
            self.tensors = data["tensors"]  # Shape: (N, 8, 8, 18), uint8
            self.outcomes = data["outcomes"]  # Shape: (N,), int8

        if len(self.tensors) == 0:
            raise ValueError(f"Dataset in {path} contains 0 examples.")

    def __len__(self) -> int:
        return len(self.outcomes)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Convert (8, 8, 18) uint8 -> (18, 8, 8) float32
        tensor_np = self.tensors[idx].transpose(2, 0, 1).astype(np.float32)
        target = int(self.outcomes[idx])
        return torch.from_numpy(tensor_np), torch.tensor(target, dtype=torch.long)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """
    Evaluate model on a dataset.
    Returns:
        (avg_loss, accuracy, log_loss/cross_entropy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size

            preds = torch.argmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0, 0.0

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy, avg_loss


def train_model(
    train_dataset_path: str | Path,
    val_dataset_path: str | Path,
    output_dir: str | Path,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    num_filters: int = 64,
    num_blocks: int = 3,
    dropout: float = 0.2,
    device_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train ChessOutcomeCNN on train dataset and validate against validation dataset.
    Strictly forbids loading or evaluating test datasets.
    """
    set_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Device selection
    if device_name:
        device = torch.device(device_name)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Dataset and DataLoaders
    print(f"Loading training data from:   {train_dataset_path}")
    train_dataset = ChessPositionDataset(train_dataset_path)
    print(f"Loading validation data from: {val_dataset_path}")
    val_dataset = ChessPositionDataset(val_dataset_path)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Model, Optimizer, Loss
    model = ChessOutcomeCNN(
        in_channels=18,
        num_filters=num_filters,
        num_blocks=num_blocks,
        dropout=dropout,
        num_classes=3,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 4. Save Config
    config = {
        "model_architecture": "ChessOutcomeCNN",
        "num_filters": num_filters,
        "num_blocks": num_blocks,
        "dropout": dropout,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "device": str(device),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "train_dataset_path": str(train_dataset_path),
        "val_dataset_path": str(val_dataset_path),
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # 5. Training Loop
    metrics_history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0

    print(f"\nStarting training on {device} (Epochs: {epochs}, Batch size: {batch_size}, LR: {lr})")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    print("-" * 75)

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_sz = targets.size(0)
            train_loss_total += loss.item() * batch_sz
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == targets).sum().item()
            train_total += batch_sz

        epoch_train_loss = train_loss_total / train_total if train_total > 0 else 0.0
        epoch_train_acc = train_correct / train_total if train_total > 0 else 0.0

        epoch_val_loss, epoch_val_acc, epoch_val_log_loss = evaluate(
            model, val_loader, criterion, device
        )

        metrics_entry = {
            "epoch": epoch,
            "train_loss": round(epoch_train_loss, 4),
            "train_accuracy": round(epoch_train_acc, 4),
            "val_loss": round(epoch_val_loss, 4),
            "val_accuracy": round(epoch_val_acc, 4),
            "val_log_loss": round(epoch_val_log_loss, 4),
        }
        metrics_history.append(metrics_entry)

        # Checkpoint if lowest validation loss
        is_best = epoch_val_loss < best_val_loss
        if is_best:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": epoch_val_loss,
                "val_accuracy": epoch_val_acc,
                "config": config,
            }
            torch.save(checkpoint, out_dir / "best_model.pt")

        best_mark = " * [BEST]" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}{best_mark}"
        )

    total_time = round(time.time() - start_time, 2)
    print("-" * 75)
    print(f"Training completed in {total_time}s. Best Epoch: {best_epoch} (Val Loss: {best_val_loss:.4f})")

    # 6. Save metrics CSV
    metrics_csv_path = out_dir / "metrics.csv"
    with open(metrics_csv_path, "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,train_accuracy,val_loss,val_accuracy,val_log_loss\n")
        for m in metrics_history:
            f.write(f"{m['epoch']},{m['train_loss']},{m['train_accuracy']},{m['val_loss']},{m['val_accuracy']},{m['val_log_loss']}\n")

    # 7. Generate Training Curve Plot
    try:
        epochs_arr = [m["epoch"] for m in metrics_history]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        ax1.plot(epochs_arr, [m["train_loss"] for m in metrics_history], label="Train Loss", color="tab:blue")
        ax1.plot(epochs_arr, [m["val_loss"] for m in metrics_history], label="Val Loss", color="tab:orange")
        ax1.axvline(best_epoch, linestyle="--", color="gray", label=f"Best Epoch ({best_epoch})")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Cross Entropy Loss")
        ax1.set_title("Training & Validation Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs_arr, [m["train_accuracy"] for m in metrics_history], label="Train Acc", color="tab:blue")
        ax2.plot(epochs_arr, [m["val_accuracy"] for m in metrics_history], label="Val Acc", color="tab:orange")
        ax2.axvline(best_epoch, linestyle="--", color="gray", label=f"Best Epoch ({best_epoch})")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Training & Validation Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_dir / "training_curve.png", dpi=150)
        plt.close()
    except Exception as e:
        print(f"Warning: Failed to render training curves plot: {e}")

    # 8. Save Notes
    with open(out_dir / "notes.md", "w", encoding="utf-8") as f:
        f.write(f"# Run Summary\n\n")
        f.write(f"- **Model:** {config['model_architecture']}\n")
        f.write(f"- **Device:** {config['device']}\n")
        f.write(f"- **Epochs:** {epochs} (Best Epoch: {best_epoch})\n")
        f.write(f"- **Best Validation Loss:** {best_val_loss:.4f}\n")
        f.write(f"- **Total Training Time:** {total_time}s\n")
        f.write(f"- **Notes:** Final test dataset was strictly preserved and never touched during this training run.\n")

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "metrics": metrics_history,
        "config": config,
        "output_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Chess Outcome CNN model.")
    parser.add_argument(
        "--train-data",
        type=str,
        default="data/processed/train_positions.npz",
        help="Path to train_positions.npz",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default="data/processed/val_positions.npz",
        help="Path to val_positions.npz",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="experiments/run_outcome_cnn",
        help="Directory to save checkpoint, metrics.csv, and training curves.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--num-filters", type=int, default=64, help="Number of convolution filters.")
    parser.add_argument("--num-blocks", type=int, default=3, help="Number of residual ConvBlocks.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability.")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cpu', 'cuda').")

    args = parser.parse_args()

    train_path = Path(args.train_data)
    val_path = Path(args.val_data)

    if not train_path.exists():
        print(f"Error: Training dataset does not exist: {train_path}", file=sys.stderr)
        sys.exit(1)
    if not val_path.exists():
        print(f"Error: Validation dataset does not exist: {val_path}", file=sys.stderr)
        sys.exit(1)

    train_model(
        train_dataset_path=train_path,
        val_dataset_path=val_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        num_filters=args.num_filters,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
