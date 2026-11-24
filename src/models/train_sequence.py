"""
train_sequence.py
=================
Training script for the GRU‑based ``SequenceOutcomeModel``.
It follows the same conventions as ``src/models/train_outcome.py``:
* deterministic seeding
* strict separation of train / validation / test (test never loaded)
* checkpointing on best validation loss (lowest validation loss)
* logs configuration & metrics to ``output_dir``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.sequence_outcome import SequenceOutcomeModel
from src.models.sequence_dataset import SequenceDataset, MultiChunkDataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> Dict[str, Any]:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    loss_sum = 0.0
    total_samples = 0
    with torch.no_grad():
        for positions, white_elo, black_elo, label in loader:
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            label = label.to(device)
            logits = model(positions, white_elo, black_elo)
            # compute loss for this batch
            batch_loss = criterion(logits, label)
            batch_sz = label.size(0)
            loss_sum += batch_loss.item() * batch_sz
            total_samples += batch_sz
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(label.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    per_class_recall = recall_score(all_labels, all_preds, average=None, zero_division=0)
    conf_mat = confusion_matrix(all_labels, all_preds, labels=[0,1,2])
    avg_loss = loss_sum / total_samples if total_samples > 0 else float('nan')
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_recall": per_class_recall.tolist(),
        "confusion_matrix": conf_mat.tolist(),
        "val_loss": avg_loss,
    }

def _load_chunk_paths(path_str: str) -> List[pathlib.Path]:
    """Load chunk paths from a manifest JSON or return single NPZ path."""
    path = pathlib.Path(path_str)
    if path.suffix == ".json":
        import json
        with open(path, "r") as f:
            manifest = json.load(f)
        return [pathlib.Path(p) for p in manifest["chunks"]]
    return [path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SequenceOutcomeModel")
    parser.add_argument("--train_npz", type=str, required=True, help="Path to train *.npz or manifest.json")
    parser.add_argument("--val_npz", type=str, required=True, help="Path to validation *.npz or manifest.json")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for logs & checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto‑detect if omitted)")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="AdamW weight decay")
    parser.add_argument("--label_smoothing", type=float, default=0.05, help="CrossEntropy label smoothing")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping max norm")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    # Datasets & loaders (supports single NPZ or manifest JSON for MultiChunkDataset)
    train_chunks = _load_chunk_paths(args.train_npz)
    val_chunks = _load_chunk_paths(args.val_npz)
    if len(train_chunks) == 1:
        train_dataset = SequenceDataset(train_chunks[0], window_len=args.window_len, stride=args.stride)
    else:
        train_dataset = MultiChunkDataset(train_chunks, window_len=args.window_len, stride=args.stride)
    if len(val_chunks) == 1:
        val_dataset = SequenceDataset(val_chunks[0], window_len=args.window_len, stride=args.stride)
    else:
        val_dataset = MultiChunkDataset(val_chunks, window_len=args.window_len, stride=args.stride)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SequenceOutcomeModel().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_loss = float('inf')
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_samples = 0
        for positions, white_elo, black_elo, label in train_loader:
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            logits = model(positions, white_elo, black_elo)
            loss = criterion(logits, label)
            batch_sz = label.size(0)
            epoch_loss_sum += loss.item() * batch_sz
            epoch_samples += batch_sz
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        epoch_train_loss = epoch_loss_sum / epoch_samples if epoch_samples > 0 else float('nan')
        # Validation
        metrics = evaluate(model, val_loader, device, criterion)
        # add training loss to metrics dict
        metrics["train_loss"] = epoch_train_loss
        print(f"Epoch {epoch}/{args.epochs} – train loss {epoch_train_loss:.4f} – val loss {metrics['val_loss']:.4f} – acc {metrics['accuracy']:.4f}")
        # checkpoint on best validation loss with early stopping
        if metrics["val_loss"] < best_val_loss:
            best_val_loss = metrics["val_loss"]
            ckpt_path = out_dir / "best_checkpoint.pt"
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, ckpt_path)
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= 3:
                print(f"Early stopping at epoch {epoch} (no improvement for {no_improve_epochs} epochs)")
                break
        # record history
        history.append({
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "val_loss": metrics["val_loss"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "per_class_recall": metrics["per_class_recall"],
            "confusion_matrix": metrics["confusion_matrix"],
        })
    # Save final config & metrics
    config = {
        "model": "SequenceOutcomeModel",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "grad_clip": args.grad_clip,
        "window_len": args.window_len,
        "stride": args.stride,
        "seed": args.seed,
        "device": str(device),
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    # final evaluation on validation set
    final_metrics = evaluate(model, val_loader, device, criterion)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
    # Save training history
    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

if __name__ == "__main__":
    main()

