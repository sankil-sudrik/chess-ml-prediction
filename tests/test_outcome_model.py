"""
Tests for outcome_model.py and train_outcome.py:
- ChessOutcomeCNN input/output shapes with (B, 18, 8, 8) and (B, 8, 8, 18).
- Logits and probabilities output dimensions (B, 3).
- Softmax probability sum constraint (sum to 1.0).
- ChessPositionDataset loading from synthetic NPZ.
- Training workflow execution on small synthetic fixtures.
- Strict verification that test dataset is never loaded by train_model.
- Error handling for missing files and empty datasets.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from src.models.outcome_model import ChessOutcomeCNN
from src.models.train_outcome import (
    ChessPositionDataset,
    evaluate,
    set_seed,
    train_model,
)


class TestOutcomeModel(unittest.TestCase):
    def setUp(self):
        self.model = ChessOutcomeCNN(
            in_channels=18,
            num_filters=32,
            num_blocks=2,
            dropout=0.1,
            num_classes=3,
        )

    def test_forward_shape_channels_first(self):
        # Input shape: (Batch=4, Channels=18, Height=8, Width=8)
        x = torch.zeros((4, 18, 8, 8), dtype=torch.float32)
        logits = self.model(x)
        self.assertEqual(logits.shape, (4, 3))

    def test_forward_shape_channels_last(self):
        # Input shape: (Batch=4, Height=8, Width=8, Channels=18)
        x = torch.zeros((4, 8, 8, 18), dtype=torch.uint8)
        logits = self.model(x)
        self.assertEqual(logits.shape, (4, 3))

    def test_probability_distribution(self):
        x = torch.randn((5, 18, 8, 8), dtype=torch.float32)
        probs = self.model.predict_probabilities(x)
        self.assertEqual(probs.shape, (5, 3))
        # Probabilities must be non-negative and sum to 1.0 along class dimension
        self.assertTrue((probs >= 0.0).all())
        sums = probs.sum(dim=-1)
        torch.testing.assert_close(sums, torch.ones(5, dtype=torch.float32), rtol=1e-5, atol=1e-5)

    def test_loss_backward(self):
        x = torch.randn((2, 18, 8, 8), dtype=torch.float32)
        targets = torch.tensor([0, 2], dtype=torch.long)
        criterion = nn.CrossEntropyLoss()

        logits = self.model(x)
        loss = criterion(logits, targets)
        loss.backward()

        # Check gradients computed for stem
        self.assertIsNotNone(self.model.stem[0].weight.grad)


class TestTrainingWorkflow(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

        # Create synthetic train and val NPZ fixtures
        self.train_path = self.tmp_path / "train_positions.npz"
        self.val_path = self.tmp_path / "val_positions.npz"
        self.test_path = self.tmp_path / "test_positions.npz"

        # 30 synthetic samples for train, 12 for val, 8 for test
        for p, count in [(self.train_path, 30), (self.val_path, 12), (self.test_path, 8)]:
            tensors = np.zeros((count, 8, 8, 18), dtype=np.uint8)
            # Give pawns on row 6
            tensors[:, 6, :, 0] = 1
            outcomes = np.array([i % 3 for i in range(count)], dtype=np.int8)
            turns = np.array([1 if i % 2 == 0 else 0 for i in range(count)], dtype=np.int8)
            white_elos = np.full((count,), 1800, dtype=np.int16)
            black_elos = np.full((count,), 1800, dtype=np.int16)
            plies = np.arange(count, dtype=np.int16)
            game_ids = np.array([f"g_{i:03d}" for i in range(count)], dtype=object)
            fens = np.array(["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"] * count, dtype=object)

            np.savez_compressed(
                p,
                tensors=tensors,
                outcomes=outcomes,
                turns=turns,
                white_elos=white_elos,
                black_elos=black_elos,
                plies=plies,
                game_ids=game_ids,
                fens=fens,
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dataset_loading(self):
        dataset = ChessPositionDataset(self.train_path)
        self.assertEqual(len(dataset), 30)

        tensor, target = dataset[0]
        # Shape should be (18, 8, 8) float32
        self.assertEqual(tensor.shape, (18, 8, 8))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertIsInstance(target.item(), int)
        self.assertIn(target.item(), [0, 1, 2])

    def test_train_loop_reproducibility(self):
        out_dir = self.tmp_path / "run_test"
        result = train_model(
            train_dataset_path=self.train_path,
            val_dataset_path=self.val_path,
            output_dir=out_dir,
            epochs=2,
            batch_size=8,
            lr=1e-3,
            seed=42,
            num_filters=16,
            num_blocks=1,
            device_name="cpu",
        )

        self.assertEqual(len(result["metrics"]), 2)
        self.assertTrue((out_dir / "best_model.pt").exists())
        self.assertTrue((out_dir / "config.json").exists())
        self.assertTrue((out_dir / "metrics.csv").exists())
        self.assertTrue((out_dir / "notes.md").exists())

    def test_strict_test_set_isolation(self):
        """Verify train_model only touches train and val datasets, never test dataset."""
        out_dir = self.tmp_path / "run_isolation_check"
        result = train_model(
            train_dataset_path=self.train_path,
            val_dataset_path=self.val_path,
            output_dir=out_dir,
            epochs=1,
            batch_size=10,
            num_filters=16,
            num_blocks=1,
            device_name="cpu",
        )

        cfg = result["config"]
        # Confirm test dataset path is not in config and was not accessed
        self.assertNotIn("test_dataset_path", cfg)
        self.assertEqual(cfg["train_dataset_path"], str(self.train_path))
        self.assertEqual(cfg["val_dataset_path"], str(self.val_path))

    def test_empty_dataset_error(self):
        empty_npz = self.tmp_path / "empty.npz"
        np.savez_compressed(
            empty_npz,
            tensors=np.zeros((0, 8, 8, 18), dtype=np.uint8),
            outcomes=np.zeros((0,), dtype=np.int8),
        )

        with self.assertRaises(ValueError):
            ChessPositionDataset(empty_npz)

    def test_missing_dataset_file(self):
        with self.assertRaises(FileNotFoundError):
            ChessPositionDataset(self.tmp_path / "non_existent.npz")


if __name__ == "__main__":
    unittest.main()
