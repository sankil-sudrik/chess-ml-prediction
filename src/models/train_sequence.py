"""
train_sequence.py
=================
Training script for the GRU‑based ``SequenceOutcomeModel``.
It follows the same conventions as ``src/models/train_outcome.py``:
* deterministic seeding
* strict separation of train / validation / test (test never loaded)
* checkpointing on best validation loss (or highest accuracy)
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
from src.models.sequence_dataset import SequenceDataset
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

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    with torch.no_grad():
        for positions, white_elo, black_elo, label in loader:
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            logits = model(positions, white_elo, black_elo)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(label.numpy())
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    per_class_recall = recall_score(all_labels, all_preds, average=None, zero_division=0)
    conf_mat = confusion_matrix(all_labels, all_preds, labels=[0,1,2])
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_recall": per_class_recall.tolist(),
        "confusion_matrix": conf_mat.tolist(),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Train SequenceOutcomeModel")
    parser.add_argument("--train_npz", type=str, required=True, help="Path to train *.npz")
    parser.add_argument("--val_npz", type=str, required=True, help="Path to validation *.npz")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for logs & checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto‑detect if omitted)")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    # Datasets & loaders
    train_dataset = SequenceDataset(args.train_npz, window_len=args.window_len, stride=args.stride)
    val_dataset = SequenceDataset(args.val_npz, window_len=args.window_len, stride=args.stride)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SequenceOutcomeModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for positions, white_elo, black_elo, label in train_loader:
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            logits = model(positions, white_elo, black_elo)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
        # Validation
        metrics = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs} – val acc {metrics['accuracy']:.4f} macro_f1 {metrics['macro_f1']:.4f}")
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            ckpt_path = out_dir / "best_checkpoint.pt"
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, ckpt_path)
    # Save final config & metrics
    config = {
        "model": "SequenceOutcomeModel",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "window_len": args.window_len,
        "stride": args.stride,
        "seed": args.seed,
        "device": str(device),
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    # final evaluation on validation set
    final_metrics = evaluate(model, val_loader, device)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

if __name__ == "__main__":
    main()

