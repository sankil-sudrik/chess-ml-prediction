"""
train_sequence.py
=================
Training script for the GRU‑based ``SequenceOutcomeModel`` with memory-bounded
streaming pipeline, chunk interleaving, streaming validation, checkpoint resume,
and GPU utilization reporting.

Features:
* Memory-bounded chunk streaming with bounded multi-chunk cache
* Weighted chunk sampling + interleaved mini-batches to prevent chunk-specific bias
* Streaming validation (sequential, deterministic)
* Checkpoint save/load with optimizer state for resume capability
* GPU memory/utilization reporting per epoch
* Early stopping on validation loss
* Configurable cache size, batch size, workers
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from src.models.sequence_outcome import SequenceOutcomeModel
from src.models.sequence_dataset import (
    FixedSubsetSampler,
    SequenceDataset,
    StreamingMultiChunkDataset,
    StreamingMultiChunkDatasetVal,
    StreamingSampler,
    discover_chunks,
)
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


def get_gpu_memory_info() -> Dict[str, float]:
    """Get current GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "free_mb": 0.0}
    allocated = torch.cuda.memory_allocated() / (1024 * 1024)
    reserved = torch.cuda.memory_reserved() / (1024 * 1024)
    # Get total GPU memory
    props = torch.cuda.get_device_properties(0)
    total = props.total_memory / (1024 * 1024)
    free = total - reserved
    return {"allocated_mb": allocated, "reserved_mb": reserved, "free_mb": free, "total_mb": total}


def get_gpu_utilization() -> Optional[float]:
    """Get GPU compute utilization percentage.

    Returns None if unable to measure compute utilization (requires nvidia-ml-py/pynvml).
    Does NOT return memory pressure - that is reported separately via get_gpu_memory_info().
    """
    if not torch.cuda.is_available():
        return None
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return float(utilization.gpu)
    except Exception:
        # pynvml not available or failed - compute utilization unavailable
        return None


def get_system_ram_info() -> Dict[str, float]:
    """Get system RAM usage in MB."""
    import psutil
    mem = psutil.virtual_memory()
    return {
        "total_mb": mem.total / (1024 * 1024),
        "available_mb": mem.available / (1024 * 1024),
        "used_mb": mem.used / (1024 * 1024),
        "percent": mem.percent,
    }


def detect_and_configure_device(args_device: Optional[str] = None, force_gpu: bool = False) -> tuple[torch.device, Dict[str, Any]]:
    """
    Detect and configure the training device with full GPU information reporting.

    Returns:
        device: torch.device to use
        device_info: dict with full GPU/CPU info for logging
    """
    device_info = {
        "cuda_available": torch.cuda.is_available(),
        "device_requested": args_device,
        "force_gpu": force_gpu,
    }

    if torch.cuda.is_available():
        device = torch.device("cuda" if args_device is None or args_device == "cuda" else "cpu")
        props = torch.cuda.get_device_properties(0)
        device_info.update({
            "gpu_name": props.name,
            "gpu_total_memory_gb": props.total_memory / (1024**3),
            "gpu_compute_capability": f"{props.major}.{props.minor}",
            "gpu_multiprocessor_count": props.multi_processor_count,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        })
    else:
        device = torch.device("cpu")
        device_info.update({
            "gpu_name": None,
            "gpu_total_memory_gb": 0.0,
            "reason": "CUDA not available",
        })

    # Add CPU/RAM info
    import psutil
    device_info.update({
        "cpu_count": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": psutil.virtual_memory().total / (1024**3),
    })

    # Determine mixed precision capability
    if torch.cuda.is_available() and device.type == "cuda":
        # BF16 supported on Ampere (sm_80+) and newer
        props = torch.cuda.get_device_properties(0)
        device_info["supports_bf16"] = props.major >= 8
        device_info["supports_fp16"] = props.major >= 7  # Volta+
        device_info["recommended_precision"] = "bf16" if device_info["supports_bf16"] else "fp16"
    else:
        device_info["supports_bf16"] = False
        device_info["supports_fp16"] = False
        device_info["recommended_precision"] = "fp32"

    return device, device_info


def print_device_info(device_info: Dict[str, Any]) -> None:
    """Print comprehensive device information."""
    print("\n" + "=" * 60)
    print("DEVICE CONFIGURATION")
    print("=" * 60)
    print(f"Training device: {'cuda' if device_info['cuda_available'] else 'cpu'}")
    print(f"Device requested: {device_info['device_requested']}")
    print(f"Force GPU: {device_info['force_gpu']}")

    if device_info["cuda_available"]:
        print(f"GPU: {device_info['gpu_name']}")
        print(f"GPU Memory: {device_info['gpu_total_memory_gb']:.1f} GB")
        print(f"Compute Capability: {device_info['gpu_compute_capability']}")
        print(f"Multiprocessors: {device_info['gpu_multiprocessor_count']}")
        print(f"CUDA Version: {device_info['cuda_version']}")
        print(f"cuDNN Version: {device_info['cudnn_version']}")
        print(f"Mixed Precision: BF16={device_info['supports_bf16']}, FP16={device_info['supports_fp16']}")
        print(f"Recommended Precision: {device_info['recommended_precision']}")
    else:
        print(f"GPU: Not available ({device_info.get('reason', 'unknown')})")

    print(f"CPU Cores (Physical): {device_info['cpu_count']}")
    print(f"CPU Cores (Logical): {device_info['cpu_count_logical']}")
    print(f"System RAM: {device_info['ram_total_gb']:.1f} GB")
    print("=" * 60 + "\n")


def evaluate(
    model: SequenceOutcomeModel,
    loader: DataLoader,
    device: torch.device,
    criterion_outcome: nn.Module,
    criterion_move: Optional[nn.Module] = None,
    multi_task_lambda: float = 0.5,
    epoch: int = 0,
    precision: str = "fp32",
) -> Dict[str, Any]:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    move_correct_top1: List[int] = []
    move_correct_top3: List[int] = []
    move_correct_top5: List[int] = []
    move_total_valid: int = 0
    loss_sum = 0.0  # outcome loss only
    combined_loss_sum = 0.0  # combined loss (outcome + lambda * move)
    combined_samples = 0  # samples whose combined loss was finite
    nonfinite_val_batches = 0  # batches skipped because their loss was inf/nan
    total_samples = 0
    gpu_mem_before = get_gpu_memory_info()
    use_amp = precision != "fp32" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.no_grad():
        for positions, white_elo, black_elo, label, move_label in loader:
            positions = positions.to(device, non_blocking=True)
            white_elo = white_elo.to(device, non_blocking=True)
            black_elo = black_elo.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            move_label = move_label.to(device, non_blocking=True) if move_label is not None else None

            # Mixed precision inference
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits_outcome, logits_move = model(positions, white_elo, black_elo)

            # Outcome loss
            # Losses in float32 for numerical safety under fp16
            loss_outcome = criterion_outcome(logits_outcome.float(), label)
            batch_sz = label.size(0)
            loss_sum += loss_outcome.item() * batch_sz

            # Combined loss (for checkpoint/early stopping)
            combined_loss = loss_outcome
            if move_label is not None and criterion_move is not None:
                valid_mask = (move_label >= 0)
                if valid_mask.any():
                    loss_move = criterion_move(logits_move[valid_mask].float(), move_label[valid_mask])
                    combined_loss = loss_outcome + multi_task_lambda * loss_move
            if torch.isfinite(combined_loss):
                combined_loss_sum += combined_loss.item() * batch_sz
                combined_samples += batch_sz
            else:
                nonfinite_val_batches += 1

            total_samples += batch_sz
            preds = torch.argmax(logits_outcome, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(label.cpu().numpy())

            # Move metrics (only if move_label provided and valid)
            if move_label is not None and criterion_move is not None:
                valid_mask = (move_label >= 0)
                move_total_valid += int(valid_mask.sum().item())
                if move_total_valid > 0:
                    # Top-1 accuracy
                    top1_pred = torch.argmax(logits_move, dim=1)
                    move_correct_top1.append(int((top1_pred[valid_mask] == move_label[valid_mask]).sum().item()))
                    # Top-3 accuracy
                    top3_pred = torch.topk(logits_move, 3, dim=1).indices
                    move_correct_top3.append(int((top3_pred[valid_mask] == move_label[valid_mask].unsqueeze(1)).any(dim=1).sum().item()))
                    # Top-5 accuracy
                    top5_pred = torch.topk(logits_move, 5, dim=1).indices
                    move_correct_top5.append(int((top5_pred[valid_mask] == move_label[valid_mask].unsqueeze(1)).any(dim=1).sum().item()))

    gpu_mem_after = get_gpu_memory_info()
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    per_class_recall = recall_score(all_labels, all_preds, average=None, zero_division=0)
    conf_mat = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    avg_loss = loss_sum / total_samples if total_samples > 0 else float("nan")
    avg_combined_loss = combined_loss_sum / combined_samples if combined_samples > 0 else float("nan")
    if nonfinite_val_batches > 0:
        print(f"  Validation: skipped {nonfinite_val_batches} batch(es) with non-finite combined loss")

    # Move metrics
    move_metrics: Dict[str, Any] = {
        "move_top1_accuracy": sum(move_correct_top1) / move_total_valid if move_total_valid > 0 else float("nan"),
        "move_top3_accuracy": sum(move_correct_top3) / move_total_valid if move_total_valid > 0 else float("nan"),
        "move_top5_accuracy": sum(move_correct_top5) / move_total_valid if move_total_valid > 0 else float("nan"),
        "move_valid_count": move_total_valid,
    }

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_recall": per_class_recall.tolist(),
        "confusion_matrix": conf_mat.tolist(),
        "val_loss": avg_loss,  # outcome loss only (backward compat)
        "val_combined_loss": avg_combined_loss,  # combined loss for checkpoint/early stopping
        "val_nonfinite_batches": nonfinite_val_batches,
        "gpu_mem_allocated_mb": gpu_mem_after["allocated_mb"],
        "gpu_mem_reserved_mb": gpu_mem_after["reserved_mb"],
        **move_metrics,
    }


def load_checkpoint(
    checkpoint_path: pathlib.Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
    current_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load model checkpoint with optional optimizer state for resume.

    Validates configuration compatibility if current_config is provided.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Validate config compatibility
    if current_config is not None and "config" in checkpoint:
        saved_config = checkpoint["config"]
        # Check critical hyperparameters match
        critical_keys = ["model", "window_len", "stride", "seed"]
        for key in critical_keys:
            if key in saved_config and key in current_config:
                if saved_config[key] != current_config[key]:
                    raise ValueError(
                        f"Config mismatch on resume: {key} differs "
                        f"(saved: {saved_config[key]}, current: {current_config[key]})"
                    )

    model.load_state_dict(checkpoint["model_state_dict"])
    result = {"epoch": checkpoint.get("epoch", 0), "best_val_loss": checkpoint.get("best_val_loss", float("inf"))}
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        result["optimizer_loaded"] = True
    else:
        result["optimizer_loaded"] = False
    return result


def save_checkpoint(
    checkpoint_path: pathlib.Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    config: Dict[str, Any],
) -> None:
    """Save checkpoint with model, optimizer, epoch, and config.

    Uses atomic write (write to temp, then rename) to prevent corruption.
    """
    import tempfile
    import os

    checkpoint_data = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "config": config,
    }

    # Atomic write: write to temp file in same directory, then rename
    with tempfile.NamedTemporaryFile(
        mode='wb',
        dir=checkpoint_path.parent,
        delete=False,
        prefix=f".{checkpoint_path.name}.tmp.",
        suffix=".pt"
    ) as tmp_file:
        torch.save(checkpoint_data, tmp_file)
        tmp_path = pathlib.Path(tmp_file.name)

    # Atomic rename (overwrites on POSIX, may fail on Windows if destination exists)
    try:
        os.replace(tmp_path, checkpoint_path)
    except Exception:
        # Fallback for Windows: remove destination first
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        os.replace(tmp_path, checkpoint_path)


def _derive_move_from_fens(fen_from: str, fen_to: str) -> int:
    """Derive the move action_id from two consecutive FEN strings (fast version).

    Compares board tensors directly instead of iterating all legal moves.
    """
    from src.models.fast_move_derivation import derive_move_fast_from_fens
    return derive_move_fast_from_fens(fen_from, fen_to)


def _load_chunk_paths(path_str: str) -> List[pathlib.Path]:
    """Load chunk paths from a manifest JSON or discover via filesystem."""
    path = pathlib.Path(path_str)
    if path.suffix == ".json":
        import json
        with open(path, "r") as f:
            manifest = json.load(f)
        return [pathlib.Path(p) for p in manifest["chunks"]]
    # If it's a directory, discover chunks
    if path.is_dir():
        # Try to infer split from directory name
        split = path.name
        if split in ("train", "val", "test"):
            return discover_chunks(path.parent, split)
        # Otherwise search recursively
        return discover_chunks(path, "train")  # default
    return [path]


def create_dataloaders(
    train_chunks: List[pathlib.Path],
    val_chunks: List[pathlib.Path],
    batch_size: int,
    window_len: int,
    stride: int,
    cache_size: int,
    num_workers: int,
    epoch: int = 0,
    seed: int = 42,
    train_sample_frac: float = 1.0,
    val_max_windows: Optional[int] = 200000,
    train_chunks_per_epoch: Optional[int] = None,
    val_num_chunks: Optional[int] = None,
) -> tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders with streaming datasets."""
    # Train pipeline holds only one training chunk in memory at a time
    train_dataset = StreamingMultiChunkDataset(
        train_chunks,
        window_len=window_len,
        stride=stride,
        cache_size=1,
    )
    train_sampler = StreamingSampler(
        train_dataset,
        epoch=epoch,
        seed=seed,
        sample_frac=train_sample_frac,
        chunks_per_epoch=train_chunks_per_epoch,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    # Validation uses a fixed set of chunks chosen once from the seed (same every epoch)
    if val_num_chunks is not None and val_num_chunks < len(val_chunks):
        pick_rng = np.random.default_rng(seed)
        picked = sorted(pick_rng.choice(len(val_chunks), size=int(val_num_chunks), replace=False).tolist())
        val_chunks = [val_chunks[i] for i in picked]

    # Validation dataset (sequential, fixed subset up to val_max_windows)
    val_dataset = StreamingMultiChunkDatasetVal(
        val_chunks,
        window_len=window_len,
        stride=stride,
        cache_size=cache_size,
    )
    val_sampler = FixedSubsetSampler(
        len(val_dataset),
        max_windows=val_max_windows,
        seed=seed,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return train_loader, val_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SequenceOutcomeModel with streaming pipeline")
    parser.add_argument("--train_npz", type=str, required=True, help="Path to train *.npz, manifest.json, or chunk directory")
    parser.add_argument("--val_npz", type=str, required=True, help="Path to validation *.npz, manifest.json, or chunk directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for logs & checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detect if omitted)")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="AdamW weight decay")
    parser.add_argument("--label_smoothing", type=float, default=0.05, help="CrossEntropy label smoothing")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping max norm")
    parser.add_argument("--cache_size", type=int, default=2, help="Number of chunks to keep in cache simultaneously")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (0 for single-threaded)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--init_weights", type=str, default=None, help="Path to checkpoint to initialize weights from (strict=False, move_head.* and spatial.* allowed to be missing)")
    parser.add_argument("--spatial_branch", action="store_true", help="Add the branch that keeps piece locations (off = original model)")
    parser.add_argument("--spatial_channels", type=int, default=32, help="Width of the spatial branch")
    parser.add_argument("--spatial_blocks", type=int, default=3, help="Residual blocks in the spatial branch")
    parser.add_argument("--report_gpu_every", type=int, default=1, help="Report GPU memory/utilization every N epochs")
    parser.add_argument("--multi_task_lambda", type=float, default=0.5, help="Weight for move loss in combined loss (0 = outcome only)")
    parser.add_argument("--force_gpu", action="store_true", help="Fail if GPU not available instead of falling back to CPU")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "fp32", "fp16", "bf16"], help="Mixed precision mode")
    parser.add_argument("--train_sample_frac", type=float, default=0.10, help="Fraction of train windows to sample each epoch (0.0, 1.0]")
    parser.add_argument("--val_max_windows", type=int, default=200000, help="Maximum number of validation windows to evaluate per epoch")
    parser.add_argument("--train_chunks_per_epoch", type=int, default=10, help="Number of randomly chosen train chunks read per epoch (0 = all chunks)")
    parser.add_argument("--val_num_chunks", type=int, default=20, help="Number of fixed validation chunks used for evaluation (0 = all chunks)")
    args = parser.parse_args()

    if not (0.0 < args.train_sample_frac <= 1.0):
        parser.error(f"--train_sample_frac must be in (0.0, 1.0], got {args.train_sample_frac}")

    set_seed(args.seed)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Detect and configure device with full reporting
    device, device_info = detect_and_configure_device(args.device, args.force_gpu)

    # Handle force_gpu - stop if GPU required but not available
    if args.force_gpu and not device_info["cuda_available"]:
        print("ERROR: --force_gpu specified but CUDA is not available.")
        print("Reason:", device_info.get("reason", "unknown"))
        sys.exit(1)

    # Determine precision mode
    if args.precision == "auto":
        precision = device_info["recommended_precision"]
    else:
        precision = args.precision

    # Validate precision compatibility
    if precision == "bf16" and not device_info.get("supports_bf16", False):
        print(f"WARNING: BF16 requested but not supported on this GPU. Falling back to FP16.")
        precision = "fp16"
    if precision == "fp16" and not device_info.get("supports_fp16", False):
        print(f"WARNING: FP16 requested but not supported on this GPU. Falling back to FP32.")
        precision = "fp32"

    print_device_info(device_info)
    print(f"Training precision: {precision}")

    # Load chunk paths
    train_chunks = _load_chunk_paths(args.train_npz)
    val_chunks = _load_chunk_paths(args.val_npz)
    print(f"Train chunks: {len(train_chunks)}")
    print(f"Val chunks: {len(val_chunks)}")

    # Print chunk info
    if len(train_chunks) > 1:
        # Use a temp dataset to get info
        temp_ds = StreamingMultiChunkDataset(train_chunks, window_len=args.window_len, stride=args.stride, cache_size=1)
        for info in temp_ds.get_chunk_info():
            print(f"  Chunk: {pathlib.Path(info['path']).name} – windows: {info['num_windows']} – weight: {info['weight']:.4f}")
        temp_ds.close()

    # Create initial dataloaders
    train_loader, val_loader = create_dataloaders(
        train_chunks,
        val_chunks,
        args.batch_size,
        args.window_len,
        args.stride,
        args.cache_size,
        args.num_workers,
        epoch=0,
        seed=args.seed,
        train_sample_frac=args.train_sample_frac,
        val_max_windows=args.val_max_windows,
        train_chunks_per_epoch=(args.train_chunks_per_epoch or None),
        val_num_chunks=(args.val_num_chunks or None),
    )

    model = SequenceOutcomeModel(
        spatial_branch=args.spatial_branch,
        spatial_channels=args.spatial_channels,
        spatial_blocks=args.spatial_blocks,
    ).to(device)
    print(f"Model weights: {sum(p.numel() for p in model.parameters()):,}")

    # Initialize weights from checkpoint if provided
    if args.init_weights:
        init_path = pathlib.Path(args.init_weights)
        if not init_path.exists():
            raise FileNotFoundError(f"--init_weights checkpoint not found: {init_path}")
        if args.resume:
            raise ValueError("Cannot use --init_weights and --resume together")
        print(f"Initializing weights from checkpoint: {init_path}")
        checkpoint = torch.load(init_path, map_location=device)
        state_dict = checkpoint["model_state_dict"]
        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(state_dict.keys())
        unexpected = ckpt_keys - model_keys
        if unexpected:
            raise ValueError(f"Unexpected keys in checkpoint: {sorted(unexpected)}")
        missing = model_keys - ckpt_keys
        allowed_missing = {k for k in missing if k.startswith(("move_head.", "spatial."))}
        disallowed_missing = missing - allowed_missing
        if disallowed_missing:
            raise ValueError(f"Missing keys (not move_head.* or spatial.*): {sorted(disallowed_missing)}")
        model.load_state_dict(state_dict, strict=False)
        print(f"  Loaded {len(ckpt_keys)} weights, {len(missing)} missing (allowed: move_head.*, spatial.*)")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    criterion_move = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-6
    )

    # Resume from checkpoint if provided
    start_epoch = 1
    best_val_loss = float("inf")  # combined loss
    history: List[Dict[str, Any]] = []

    # Build current config for validation on resume
    current_config = {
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
        "cache_size": args.cache_size,
        "num_workers": args.num_workers,
        "multi_task_lambda": args.multi_task_lambda,
        "spatial_branch": args.spatial_branch,
        "spatial_channels": args.spatial_channels,
        "spatial_blocks": args.spatial_blocks,
    }

    if args.resume:
        resume_path = pathlib.Path(args.resume)
        if resume_path.exists():
            print(f"Resuming from checkpoint: {resume_path}")
            resume_info = load_checkpoint(resume_path, model, optimizer, device, current_config)
            start_epoch = resume_info["epoch"] + 1
            best_val_loss = resume_info["best_val_loss"]
            print(f"Resumed at epoch {start_epoch}, best_val_loss: {best_val_loss:.4f}")
            if resume_info["optimizer_loaded"]:
                print("Optimizer state restored")
            # Load training history if exists
            history_path = out_dir / "training_history.json"
            if history_path.exists():
                with open(history_path, "r") as f:
                    history = json.load(f)
        else:
            print(f"Warning: resume checkpoint not found: {resume_path}")

    no_improve_epochs = 0

    print(f"\nStarting training from epoch {start_epoch} to {args.epochs}")
    print(f"Cache size: {args.cache_size}, Workers: {args.num_workers}")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_start = time.time()

            # Recreate train loader with new epoch for StreamingSampler
            if epoch > start_epoch:
                train_loader, val_loader = create_dataloaders(
                    train_chunks,
                    val_chunks,
                    args.batch_size,
                    args.window_len,
                    args.stride,
                    args.cache_size,
                    args.num_workers,
                    epoch=epoch - 1,  # epoch is 1-indexed for sampler
                    seed=args.seed,
                    train_sample_frac=args.train_sample_frac,
                    val_max_windows=args.val_max_windows,
                    train_chunks_per_epoch=(args.train_chunks_per_epoch or None),
                    val_num_chunks=(args.val_num_chunks or None),
                )
            else:
                # For first epoch, only create val_loader (train_loader already exists)
                val_loader = create_dataloaders(
                    train_chunks,
                    val_chunks,
                    args.batch_size,
                    args.window_len,
                    args.stride,
                    args.cache_size,
                    args.num_workers,
                    epoch=epoch - 1,
                    seed=args.seed,
                    train_sample_frac=args.train_sample_frac,
                    val_max_windows=args.val_max_windows,
                    train_chunks_per_epoch=(args.train_chunks_per_epoch or None),
                    val_num_chunks=(args.val_num_chunks or None),
                )[1]

            # Initialize GradScaler for mixed precision
            scaler = GradScaler(enabled=(precision != "fp32"))

            # Training
            model.train()
            epoch_loss_sum = 0.0
            epoch_samples = 0
            grad_norm_sum = 0.0
            grad_norm_count = 0
            skipped_nonfinite_steps = 0  # fp16 overflow steps (GradScaler skips them)
            gpu_mem_before = get_gpu_memory_info()

            for positions, white_elo, black_elo, label, move_label in train_loader:
                positions = positions.to(device, non_blocking=True)
                white_elo = white_elo.to(device, non_blocking=True)
                black_elo = black_elo.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)
                move_label = move_label.to(device, non_blocking=True)

                optimizer.zero_grad()

                # Mixed precision forward pass
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if precision == "bf16" else torch.float16, enabled=(precision != "fp32")):
                    logits_outcome, logits_move = model(positions, white_elo, black_elo)

                    # Combined loss: outcome + move (when valid move label)
                    loss_outcome = criterion(logits_outcome, label)
                    loss = loss_outcome

                    # Add move loss for valid positions only
                    if move_label is not None and (move_label >= 0).any():
                        valid_mask = (move_label >= 0)
                        loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
                        loss = loss_outcome + args.multi_task_lambda * loss_move

                batch_sz = label.size(0)
                epoch_loss_sum += loss.item() * batch_sz
                epoch_samples += batch_sz

                # Mixed precision backward pass
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if torch.isfinite(grad_norm):
                        grad_norm_sum += grad_norm.item()
                        grad_norm_count += 1
                    else:
                        skipped_nonfinite_steps += 1
                scaler.step(optimizer)
                scaler.update()

            epoch_train_loss = epoch_loss_sum / epoch_samples if epoch_samples > 0 else float("nan")
            avg_grad_norm = grad_norm_sum / grad_norm_count if grad_norm_count > 0 else 0.0
            if skipped_nonfinite_steps > 0:
                print(f"  Training: skipped {skipped_nonfinite_steps} step(s) with non-finite gradients (fp16 overflow)")

            # Close training dataset to free cached chunks (recreated each epoch)
            if hasattr(train_loader.dataset, 'close'):
                train_loader.dataset.close()

            # Validation (with mixed precision)
            gpu_mem_before_val = get_gpu_memory_info()
            metrics = evaluate(
                model, val_loader, device,
                criterion_outcome=criterion,
                criterion_move=criterion_move,
                multi_task_lambda=args.multi_task_lambda,
                epoch=epoch,
                precision=precision,
            )
            gpu_mem_after_val = get_gpu_memory_info()

            # Close validation dataset to free cached chunks
            if hasattr(val_loader.dataset, 'close'):
                val_loader.dataset.close()

            # Use combined loss for checkpoint/early stopping
            val_combined_loss = metrics.get("val_combined_loss", metrics["val_loss"])

            # Report
            epoch_time = time.time() - epoch_start
            gpu_util = get_gpu_utilization()
            gpu_mem = get_gpu_memory_info()

            util_str = f"{gpu_util:.1f}%" if gpu_util is not None else "N/A (no pynvml)"
            print(
                f"Epoch {epoch}/{args.epochs} – "
                f"train_loss: {epoch_train_loss:.4f} – "
                f"val_loss: {metrics['val_loss']:.4f} – "
                f"val_combined_loss: {val_combined_loss:.4f} – "
                f"acc: {metrics['accuracy']:.4f} – "
                f"macro_f1: {metrics['macro_f1']:.4f} – "
                f"move_top1: {metrics.get('move_top1_accuracy', float('nan')):.4f} – "
                f"move_top3: {metrics.get('move_top3_accuracy', float('nan')):.4f} – "
                f"move_top5: {metrics.get('move_top5_accuracy', float('nan')):.4f} – "
                f"avg_grad_norm: {avg_grad_norm:.4f} – "
                f"lr: {optimizer.param_groups[0]['lr']:.2e} – "
                f"time: {epoch_time:.1f}s – "
                f"GPU_mem: {gpu_mem['allocated_mb']:.0f}MB alloc / {gpu_mem['reserved_mb']:.0f}MB reserved – "
                f"GPU_compute_util: {util_str}"
            )

            # LR scheduler step (on combined validation loss)
            scheduler.step(val_combined_loss)

            # Checkpoint on best combined validation loss
            if val_combined_loss < best_val_loss:
                best_val_loss = val_combined_loss
                ckpt_path = out_dir / "best_checkpoint.pt"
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
                    "cache_size": args.cache_size,
                    "num_workers": args.num_workers,
                    "multi_task_lambda": args.multi_task_lambda,
                    "spatial_branch": args.spatial_branch,
                    "spatial_channels": args.spatial_channels,
                    "spatial_blocks": args.spatial_blocks,
                }
                save_checkpoint(ckpt_path, model, optimizer, epoch, best_val_loss, config)
                print(f"  ✓ Checkpoint saved (val_combined_loss: {best_val_loss:.4f})")
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                print(f"  No improvement for {no_improve_epochs} epoch(s)")

            # Save latest checkpoint for resume
            latest_ckpt = out_dir / "latest_checkpoint.pt"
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
                "cache_size": args.cache_size,
                "num_workers": args.num_workers,
                "multi_task_lambda": args.multi_task_lambda,
                "spatial_branch": args.spatial_branch,
                "spatial_channels": args.spatial_channels,
                "spatial_blocks": args.spatial_blocks,
            }
            save_checkpoint(latest_ckpt, model, optimizer, epoch, best_val_loss, config)

            # Early stopping (on combined validation loss)
            if no_improve_epochs >= 3:
                print(f"Early stopping at epoch {epoch} (no improvement for {no_improve_epochs} epochs)")
                break

            # Record history
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": epoch_train_loss,
                    "val_loss": metrics["val_loss"],
                    "val_combined_loss": val_combined_loss,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "per_class_recall": metrics["per_class_recall"],
                    "confusion_matrix": metrics["confusion_matrix"],
                    "move_top1_accuracy": metrics.get("move_top1_accuracy"),
                    "move_top3_accuracy": metrics.get("move_top3_accuracy"),
                    "move_top5_accuracy": metrics.get("move_top5_accuracy"),
                    "move_valid_count": metrics.get("move_valid_count"),
                    "epoch_time_sec": epoch_time,
                    "gpu_mem_allocated_mb": gpu_mem["allocated_mb"],
                    "gpu_mem_reserved_mb": gpu_mem["reserved_mb"],
                    "gpu_compute_util_pct": gpu_util,
                    "avg_grad_norm": avg_grad_norm,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )

            # Save history after each epoch
            with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    except KeyboardInterrupt:
        print("\nTraining interrupted – saving latest checkpoint...")
        latest_ckpt = out_dir / "latest_checkpoint.pt"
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
            "cache_size": args.cache_size,
            "num_workers": args.num_workers,
            "multi_task_lambda": args.multi_task_lambda,
            "spatial_branch": args.spatial_branch,
            "spatial_channels": args.spatial_channels,
            "spatial_blocks": args.spatial_blocks,
        }
        save_checkpoint(latest_ckpt, model, optimizer, epoch, best_val_loss, config)
        print("Latest checkpoint saved. Resume with --resume", latest_ckpt)
        sys.exit(1)
    except Exception as e:
        print(f"\nError during training: {e}")
        # Save latest checkpoint on error
        latest_ckpt = out_dir / "latest_checkpoint.pt"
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
            "cache_size": args.cache_size,
            "num_workers": args.num_workers,
            "multi_task_lambda": args.multi_task_lambda,
            "spatial_branch": args.spatial_branch,
            "spatial_channels": args.spatial_channels,
            "spatial_blocks": args.spatial_blocks,
        }
        save_checkpoint(latest_ckpt, model, optimizer, epoch, best_val_loss, config)
        raise

    # Final evaluation on validation set
    final_metrics = evaluate(
        model, val_loader, device,
        criterion_outcome=criterion,
        criterion_move=criterion_move,
        multi_task_lambda=args.multi_task_lambda,
        epoch=epoch,
        precision=precision,
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    # Save final config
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
        "cache_size": args.cache_size,
        "num_workers": args.num_workers,
        "multi_task_lambda": args.multi_task_lambda,
        "spatial_branch": args.spatial_branch,
        "spatial_channels": args.spatial_channels,
        "spatial_blocks": args.spatial_blocks,
        "precision": precision,
        "best_val_loss": best_val_loss,
        "final_epoch": epoch,
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Final metrics saved to {out_dir / 'metrics.json'}")
    print(f"Config saved to {out_dir / 'config.json'}")
    print(f"History saved to {out_dir / 'training_history.json'}")
    print(f"Best checkpoint: {out_dir / 'best_checkpoint.pt'}")
    print(f"Latest checkpoint: {out_dir / 'latest_checkpoint.pt'}")


if __name__ == "__main__":
    main()

