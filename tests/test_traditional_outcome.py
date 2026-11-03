# -*- coding: utf-8 -*-
"""Tests for traditional outcome utilities.

These lightweight tests verify feature extraction, label handling, and the
reproducible random sampling performed by ``load_subset``.
"""

import pathlib
import tempfile
import unittest

import numpy as np

# Import the module under test
from src.models import traditional_outcome as to


class TestTraditionalOutcome(unittest.TestCase):
    def setUp(self) -> None:
        # Create a small synthetic dataset for reuse
        self.N = 50
        # Random tensors uint8 in proper shape
        rng = np.random.default_rng(0)
        self.tensors = rng.integers(0, 2, size=(self.N, 8, 8, 18), dtype=np.uint8)
        # Random outcomes 0,1,2 int8
        self.outcomes = rng.integers(0, 3, size=(self.N,), dtype=np.int8)

    def test_extract_features_shape_and_dtype(self) -> None:
        # Without flat representation
        feats = to.extract_features(self.tensors, use_flat=False)
        self.assertEqual(feats.shape, (self.N, 19))
        self.assertEqual(feats.dtype, np.float32)
        # With flat representation
        feats_flat = to.extract_features(self.tensors, use_flat=True)
        self.assertEqual(feats_flat.shape, (self.N, 19 + 1152))
        self.assertEqual(feats_flat.dtype, np.float32)

    def test_extract_labels_valid(self) -> None:
        labels = to.extract_labels(self.outcomes)
        # Should be int64 and contain only 0,1,2
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))
        self.assertTrue(set(np.unique(labels)).issubset({0, 1, 2}))
        self.assertTrue(np.array_equal(labels, self.outcomes.astype(np.int64)))

    def test_extract_labels_invalid(self) -> None:
        bad = np.array([0, 4, 1], dtype=np.int8)
        with self.assertRaises(ValueError):
            to.extract_labels(bad)

    def test_load_subset_reproducibility(self) -> None:
        # Write temporary NPZ files
        with tempfile.TemporaryDirectory() as td:
            train_path = pathlib.Path(td) / "train.npz"
            val_path = pathlib.Path(td) / "val.npz"
            # Create separate data for train and val
            np.savez(train_path, tensors=self.tensors, outcomes=self.outcomes)
            np.savez(val_path, tensors=self.tensors, outcomes=self.outcomes)

            # First call
            X1, y1, Xv1, yv1 = to.load_subset(
                train_path, val_path, subset_size=20, val_subset=10, use_flat=False, seed=123
            )
            # Second call with same seed
            X2, y2, Xv2, yv2 = to.load_subset(
                train_path, val_path, subset_size=20, val_subset=10, use_flat=False, seed=123
            )
            # Data should be identical
            np.testing.assert_array_equal(X1, X2)
            np.testing.assert_array_equal(y1, y2)
            np.testing.assert_array_equal(Xv1, Xv2)
            np.testing.assert_array_equal(yv1, yv2)

            # Changing seed should change sampled indices
            X3, y3, Xv3, yv3 = to.load_subset(
                train_path, val_path, subset_size=20, val_subset=10, use_flat=False, seed=999
            )
            # At least one of the arrays must differ
            with self.assertRaises(AssertionError):
                np.testing.assert_array_equal(X1, X3)

    def test_invalid_tensor_shape(self) -> None:
        bad = np.zeros((self.N, 8, 8, 17), dtype=np.uint8)  # wrong channel count
        with self.assertRaises(ValueError):
            to.extract_features(bad)

    def test_load_subset_limits(self) -> None:
        # Use a dataset smaller than requested subset sizes
        small_N = 5
        rng = np.random.default_rng(1)
        tensors = rng.integers(0, 2, size=(small_N, 8, 8, 18), dtype=np.uint8)
        outcomes = rng.integers(0, 3, size=(small_N,), dtype=np.int8)
        with tempfile.TemporaryDirectory() as td:
            train_path = pathlib.Path(td) / "train.npz"
            val_path = pathlib.Path(td) / "val.npz"
            np.savez(train_path, tensors=tensors, outcomes=outcomes)
            np.savez(val_path, tensors=tensors, outcomes=outcomes)
            # Request larger subsets than available
            X_train, y_train, X_val, y_val = to.load_subset(
                train_path, val_path, subset_size=100, val_subset=50, use_flat=False, seed=0
            )
            self.assertEqual(X_train.shape[0], small_N)
            self.assertEqual(y_train.shape[0], small_N)
            self.assertEqual(X_val.shape[0], small_N)
            self.assertEqual(y_val.shape[0], small_N)

if __name__ == "__main__":
    unittest.main()

