"""traditional_outcome.py
Utility functions for a lightweight traditional‑ML baseline on the chess outcome dataset.

The encoder defined in ``src/data/board_encoder.py`` produces an 8×8×18 ``uint8`` tensor.
Each channel has a well‑documented meaning (see the docstring in that file).
We derive a compact feature vector from this tensor that can be fed to scikit‑learn models.

Features used:
- **Piece counts** for each side (12 values): sum of channels 0‑5 (White pieces) and 6‑11 (Black pieces).
- **Material balance** (White – Black) calculated with standard piece values.
- **Side to move** (binary, from channel 12).
- **Castling rights** (4 binary flags, channels 13‑16).
- **En‑passant availability** (binary, channel 17).
- **Flat board representation** (optional – the full 8×8×18 tensor flattened to 1152 values).

The ``extract_features`` function returns a NumPy ``float32`` matrix of shape ``(N, D)`` where ``D`` is the
number of engineered features (by default 19 + optional flat board). ``extract_labels`` reads the ``outcomes``
array and returns integer class IDs (0 = Black win, 1 = Draw, 2 = White win).

A convenience ``load_subset`` helper loads a reproducible slice of the training and validation NPZ files
(e.g. the first ``subset_size`` examples) and returns ``X_train, y_train, X_val, y_val`` ready for model
training.
"""

from __future__ import annotations

import pathlib
from typing import Tuple

import numpy as np

# Standard piece values for material balance (Pawn, Knight, Bishop, Rook, Queen, King)
PIECE_VALUES = np.array([1, 3, 3, 5, 9, 0], dtype=np.float32)


def extract_features(tensors: np.ndarray, use_flat: bool = False) -> np.ndarray:
    """Convert raw ``tensors`` (N,8,8,18) into a feature matrix.

    Parameters
    ----------
    tensors: np.ndarray
        ``uint8`` array of shape ``(N, 8, 8, 18)``.
    use_flat: bool, default=False
        If True, concatenate the flattened board (1152 values) to the engineered features.

    Returns
    -------
    np.ndarray
        ``float32`` matrix of shape ``(N, D)`` where ``D`` = 19 + (1152 if ``use_flat``).
    """
    if tensors.ndim != 4 or tensors.shape[3] != 18:
        raise ValueError("Expected tensors of shape (N,8,8,18)")

    # Piece counts per side (sum over board dimensions)
    white_counts = tensors[..., 0:6].sum(axis=(1, 2)).astype(np.float32)  # shape (N,6)
    black_counts = tensors[..., 6:12].sum(axis=(1, 2)).astype(np.float32)  # shape (N,6)

    # Material balance (white minus black) using standard piece values
    material_balance = (white_counts * PIECE_VALUES).sum(axis=1) - (black_counts * PIECE_VALUES).sum(axis=1)
    material_balance = material_balance[:, None]  # shape (N,1)

    # Side to move (channel 12) – all entries are identical across the board, take the first cell
    side_to_move = tensors[..., 12].reshape(tensors.shape[0], -1)[:, 0].astype(np.float32)[:, None]

    # Castling rights – channels 13‑16 are uniform across the board
    castling = tensors[..., 13:17].reshape(tensors.shape[0], -1)[:, :4].astype(np.float32)  # shape (N,4)

    # En‑passant flag – channel 17 is also uniform (0/1)
    en_passant = tensors[..., 17].reshape(tensors.shape[0], -1)[:, 0].astype(np.float32)[:, None]

    # Assemble engineered features
    engineered = np.concatenate([white_counts, black_counts, material_balance, side_to_move, castling, en_passant], axis=1)
    # engineered shape = (N, 6+6+1+1+4+1) = (N, 19)

    if use_flat:
        flat = tensors.reshape(tensors.shape[0], -1).astype(np.float32)
        return np.concatenate([engineered, flat], axis=1)
    else:
        return engineered


def extract_labels(outcomes: np.ndarray) -> np.ndarray:
    """Validate and return the integer outcome labels.

    The NPZ files store ``outcomes`` as ``int8`` with values 0,1,2.
    This function simply checks that the range is correct and returns a ``int64`` array.
    """
    if outcomes.dtype != np.int8:
        raise ValueError("Outcomes should be int8")
    uniq = np.unique(outcomes)
    if not set(uniq).issubset({0, 1, 2}):
        raise ValueError(f"Unexpected outcome values: {uniq}")
    return outcomes.astype(np.int64)


def load_subset(
    train_npz: pathlib.Path,
    val_npz: pathlib.Path,
    subset_size: int = 5000,
    val_subset: int = 1000,
    use_flat: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a reproducible subset of the training and validation datasets.

    Parameters
    ----------
    train_npz, val_npz: pathlib.Path
        Paths to the ``*_positions.npz`` files.
    subset_size: int (default 5000)
        Number of training examples to sample.
    val_subset: int (default 1000)
        Number of validation examples to sample.
    use_flat: bool
        Whether to include the full flattened board as part of the features.
    seed: int (default 42)
        Random seed for reproducible sampling.
    """
    # Load full datasets without pickle for safety
    train = np.load(train_npz, allow_pickle=False)
    val = np.load(val_npz, allow_pickle=False)

    # Determine actual sample sizes (cannot exceed available examples)
    n_train = train["tensors"].shape[0]
    n_val = val["tensors"].shape[0]
    train_n = min(subset_size, n_train)
    val_n = min(val_subset, n_val)

    rng = np.random.default_rng(seed)
    # Sample without replacement for reproducibility
    train_idx = rng.choice(n_train, size=train_n, replace=False)
    val_idx = rng.choice(n_val, size=val_n, replace=False)

    X_train = extract_features(train["tensors"][train_idx], use_flat=use_flat)
    y_train = extract_labels(train["outcomes"][train_idx])
    X_val = extract_features(val["tensors"][val_idx], use_flat=use_flat)
    y_val = extract_labels(val["outcomes"][val_idx])

    return X_train, y_train, X_val, y_val

"""Convenience entry point – the script *run_traditional_preview.py* imports this module
and calls ``load_subset`` followed by a scikit‑learn classifier. The heavy lifting (training
and evaluation) lives there so that the Kaggle notebook can simply ``import run_traditional_preview``.
"""
