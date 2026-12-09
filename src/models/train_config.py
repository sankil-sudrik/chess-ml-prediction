"""
Centralized training configuration for the multi-task chess GRU model.

This module defines all training parameters in one place, making it easy to
version, reproduce, and approve configurations.

Called by: src/models/train_sequence.py (to be updated), scripts/audit_real_data.py
Data schemas: JSON config files with ModelConfig, DataConfig, TrainConfig, LoggingConfig sections
User instruction: "Create centralized configuration file (currently args scattered in train_sequence.py)"
"""

from __future__ import annotations
import argparse
import json
import pathlib
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    model_type: str = "SequenceOutcomeModel"
    embed_dim: int = 64
    gru_hidden: int = 128
    mlp_hidden: int = 64
    dropout: float = 0.3
    rating_scale: float = 1000.0
    num_move_actions: int = 4192


@dataclass
class DataConfig:
    """Dataset and dataloader configuration."""
    train_npz: str = ""  # Path to train data (NPZ, manifest.json, or directory)
    val_npz: str = ""    # Path to validation data
    window_len: int = 8
    stride: int = 1
    sample_stride: int = 1  # Used in build_dataset.py
    cache_size: int = 2
    num_workers: int = 0
    batch_size: int = 64


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-3
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    multi_task_lambda: float = 0.5  # Weight for move loss in combined loss
    seed: int = 42
    device: str = "auto"  # "cuda", "cpu", or "auto"
    early_stopping_patience: int = 3
    lr_scheduler_patience: int = 2
    lr_scheduler_factor: float = 0.5
    min_lr: float = 1e-6


@dataclass
class LoggingConfig:
    """Logging and checkpoint configuration."""
    output_dir: str = "./runs"
    report_gpu_every: int = 1
    save_history: bool = True


@dataclass
class FullConfig:
    """Complete training configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # Runtime info (populated at runtime)
    runtime: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: pathlib.Path) -> "FullConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FullConfig":
        config = cls()
        for section_name, section_data in data.items():
            if hasattr(config, section_name) and isinstance(section_data, dict):
                section = getattr(config, section_name)
                if hasattr(section, "__dataclass_fields__"):
                    for k, v in section_data.items():
                        if hasattr(section, k):
                            setattr(section, k, v)
        return config

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "FullConfig":
        """Create config from parsed command line arguments."""
        config = cls()
        config.data.train_npz = args.train_npz
        config.data.val_npz = args.val_npz
        config.data.window_len = args.window_len
        config.data.stride = args.stride
        config.data.cache_size = args.cache_size
        config.data.num_workers = args.num_workers
        config.data.batch_size = args.batch_size
        config.train.epochs = args.epochs
        config.train.lr = args.lr
        config.train.weight_decay = args.weight_decay
        config.train.label_smoothing = args.label_smoothing
        config.train.grad_clip = args.grad_clip
        config.train.multi_task_lambda = args.multi_task_lambda
        config.train.seed = args.seed
        config.train.early_stopping_patience = 3  # Fixed for now
        config.train.lr_scheduler_patience = 2
        config.train.lr_scheduler_factor = 0.5
        config.train.min_lr = 1e-6
        config.logging.output_dir = args.output_dir
        config.logging.report_gpu_every = args.report_gpu_every
        config.train.device = args.device if args.device else "auto"
        return config

    def populate_runtime(self) -> None:
        """Populate runtime information."""
        import torch
        import sys
        import platform
        import numpy as np

        self.runtime = {
            "python_version": sys.version,
            "platform": platform.platform(),
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }

    def get_estimated_memory(self) -> Dict[str, float]:
        """Estimate RAM/VRAM requirements (rough estimates)."""
        # Per-chunk estimates based on typical chunk sizes
        # tensors: (N, 8, 8, 18) uint8 = N * 1152 bytes
        # outcomes, turns, plies, elos: ~N * 10 bytes
        # game_ids, fens: variable (strings)

        # Assume ~100k positions per chunk (typical)
        positions_per_chunk = 100_000
        tensor_mb = positions_per_chunk * 1152 / (1024 * 1024)  # ~115 MB
        metadata_mb = positions_per_chunk * 10 / (1024 * 1024)  # ~1 MB
        strings_mb = positions_per_chunk * 100 / (1024 * 1024)  # ~10 MB (est)

        ram_per_chunk = tensor_mb + metadata_mb + strings_mb  # ~126 MB
        ram_total = ram_per_chunk * self.data.cache_size  # cache_size chunks loaded

        # VRAM estimates for model + batch
        # Model: ~2M params * 4 bytes = ~8 MB
        # Batch: (B, S, 8, 8, 18) float32 = B * S * 1152 * 4 bytes
        batch_mb = self.data.batch_size * self.data.window_len * 1152 * 4 / (1024 * 1024)
        model_mb = 10  # rough estimate
        vram_total = batch_mb + model_mb + 500  # +500 MB for gradients, optimizer, etc.

        return {
            "estimated_ram_per_chunk_mb": round(ram_per_chunk, 1),
            "estimated_total_ram_mb": round(ram_total, 1),
            "estimated_vram_per_batch_mb": round(batch_mb, 1),
            "estimated_total_vram_mb": round(vram_total, 1),
            "note": "Estimates based on 100k positions/chunk. Actual varies with data.",
        }


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Add all configuration arguments to an ArgumentParser."""
    # Data args
    parser.add_argument("--train_npz", type=str, required=True, help="Path to train *.npz, manifest.json, or chunk directory")
    parser.add_argument("--val_npz", type=str, required=True, help="Path to validation *.npz, manifest.json, or chunk directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for logs & checkpoints")
    parser.add_argument("--window_len", type=int, default=8, help="Length of temporal window")
    parser.add_argument("--stride", type=int, default=1, help="Step size between windows")
    parser.add_argument("--sample_stride", type=int, default=1, help="Subsampling stride used in build_dataset")
    parser.add_argument("--cache_size", type=int, default=2, help="Number of chunks to keep in cache simultaneously")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (0 for single-threaded)")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")

    # Training args
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="AdamW weight decay")
    parser.add_argument("--label_smoothing", type=float, default=0.05, help="CrossEntropy label smoothing")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping max norm")
    parser.add_argument("--multi_task_lambda", type=float, default=0.5, help="Weight for move loss in combined loss (0 = outcome only)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Device/Logging args
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detect if omitted)")
    parser.add_argument("--report_gpu_every", type=int, default=1, help="Report GPU memory/utilization every N epochs")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")


# Default configuration values for approval
DEFAULT_CONFIG = FullConfig()

# New multi-task parameters that need approval
NEW_MULTI_TASK_PARAMS = {
    "multi_task_lambda": {
        "current_value": 0.5,
        "description": "Weight for move prediction loss in combined loss (L = L_outcome + lambda * L_move). 0 = outcome only.",
        "recommendation": "Start with 0.5. If move metrics don't improve, try 1.0. If outcome degrades, try 0.25.",
        "range": "0.0 - 2.0",
    },
    "sample_stride": {
        "current_value": 1,
        "description": "Subsampling stride used in build_dataset. Positions stored every N plies.",
        "recommendation": "Keep at 1 for maximum data. Increase to reduce dataset size.",
        "range": "1 - 10",
    },
}

# Approved architecture params (do not change without approval)
APPROVED_ARCH_PARAMS = {
    "embed_dim": 64,
    "gru_hidden": 128,
    "mlp_hidden": 64,
    "dropout": 0.3,
    "rating_scale": 1000.0,
    "num_move_actions": 4192,
    "window_len": 8,
    "stride": 1,
}

# Approved training params (do not change without approval)
APPROVED_TRAIN_PARAMS = {
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "label_smoothing": 0.05,
    "grad_clip": 1.0,
    "epochs": 20,
    "batch_size": 64,
    "early_stopping_patience": 3,
    "lr_scheduler_patience": 2,
    "lr_scheduler_factor": 0.5,
    "min_lr": 1e-6,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print default configuration")
    add_config_args(parser)
    args = parser.parse_args([])

    config = FullConfig.from_args(args)
    print(json.dumps(config.to_dict(), indent=2))