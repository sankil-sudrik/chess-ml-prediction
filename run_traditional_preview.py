"""run_traditional_preview.py
Run a lightweight traditional‑ML baseline on a small reproducible subset of the chess outcome dataset.

The script loads a subset of the training and validation NPZ files using the helper functions
in ``src.models.traditional_outcome`` and fits a scikit‑learn ``LogisticRegression`` model.
It then prints accuracy, per‑class precision/recall/F1, and a confusion matrix.

The Kaggle notebook can simply ``!python run_traditional_preview.py`` (or import the module) to
reproduce the same experiment without re‑implementing any data‑handling logic.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Ensure the project ``src`` package is importable when the script is run from the repository root.
sys.path.append(str(pathlib.Path(__file__).resolve().parent))  # adds repository root to sys.path
from src.models.traditional_outcome import load_subset


def main(
    train_npz: pathlib.Path = pathlib.Path("data/processed_csv_preview/train_positions.npz"),
    val_npz: pathlib.Path = pathlib.Path("data/processed_csv_preview/val_positions.npz"),
    subset_size: int = 5000,
    val_subset: int = 1000,
    use_flat: bool = False,
    seed: int = 42,
) -> Tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load data, train a LogisticRegression, evaluate, and print a short report.

    Parameters
    ----------
    train_npz, val_npz: pathlib.Path
        Paths to the ``*_positions.npz`` files.
    subset_size, val_subset: int
        Number of samples to draw from each split.
    use_flat: bool
        Whether to include the full flattened board as features.
    seed: int
        Random seed for reproducible sampling.
    """
    X_train, y_train, X_val, y_val = load_subset(
        train_npz,
        val_npz,
        subset_size=subset_size,
        val_subset=val_subset,
        use_flat=use_flat,
        seed=seed,
    )

    # Simple, fast baseline – multinomial logistic regression with L2 regularisation
    clf = LogisticRegression(
        multi_class="multinomial",
        solver="lbfgs",
        max_iter=200,
        C=1.0,
        n_jobs=1,  # deterministic for reproducibility
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    report = classification_report(
        y_val, y_pred, target_names=["Black win", "Draw", "White win"], output_dict=False
    )
    conf_mat = confusion_matrix(y_val, y_pred)

    print("=== Traditional‑ML preview results ===")
    print(f"Validation accuracy: {acc:.4f}")
    print("\nPer‑class precision/recall/F1:")
    print(report)
    print("\nConfusion matrix (rows = true, cols = pred):")
    print(conf_mat)

    return clf, X_val, y_val, y_pred, conf_mat


if __name__ == "__main__":
    main()
