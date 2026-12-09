"""End-to-end smoke test for train_sequence.main() entrypoint on CPU."""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from src.models.train_sequence import main as train_main


def _make_synthetic_npz(path: pathlib.Path, num_games: int = 3, plies_per_game: int = 12) -> None:
    """Create a tiny synthetic *_positions.npz file."""
    tensors = []
    outcomes = []
    game_ids = []
    plies = []
    white_elos = []
    black_elos = []

    for g in range(num_games):
        gid = f"{path.stem}_g{g}"
        for p in range(plies_per_game):
            tensors.append(np.zeros((8, 8, 18), dtype=np.uint8))
            outcomes.append(g % 3)
            game_ids.append(gid.encode())
            plies.append(p + 1)
            white_elos.append(1500 + g * 10)
            black_elos.append(1500 + g * 10)

    np.savez(
        path,
        tensors=np.array(tensors, dtype=np.uint8),
        outcomes=np.array(outcomes, dtype=np.int8),
        game_ids=np.array(game_ids),
        plies=np.array(plies, dtype=np.int32),
        white_elos=np.array(white_elos, dtype=np.int32),
        black_elos=np.array(black_elos, dtype=np.int32),
    )


class TestTrainEntrypoint(unittest.TestCase):
    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())

        # Create 2 tiny train chunks so len(train_chunks) > 1 exercises get_chunk_info() logging
        train_chunks = []
        for i in range(2):
            p = self.temp_dir / f"train_chunk_{i}.npz"
            _make_synthetic_npz(p, num_games=3, plies_per_game=12)
            train_chunks.append(str(p))

        val_chunks = []
        for i in range(2):
            p = self.temp_dir / f"val_chunk_{i}.npz"
            _make_synthetic_npz(p, num_games=2, plies_per_game=12)
            val_chunks.append(str(p))

        self.train_manifest = self.temp_dir / "train_chunks_manifest.json"
        self.val_manifest = self.temp_dir / "val_chunks_manifest.json"
        self.train_manifest.write_text(json.dumps({"chunks": train_chunks}), encoding="utf-8")
        self.val_manifest.write_text(json.dumps({"chunks": val_chunks}), encoding="utf-8")

        self.out_dir = self.temp_dir / "run_out"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _run_main(self):
        argv = [
            "train_sequence.py",
            "--train_npz", str(self.train_manifest),
            "--val_npz", str(self.val_manifest),
            "--output_dir", str(self.out_dir),
            "--epochs", "1",
            "--batch_size", "4",
            "--window_len", "4",
            "--stride", "2",
            "--train_sample_frac", "0.5",
            "--val_max_windows", "50",
            "--device", "cpu",
            "--precision", "fp32",
            "--num_workers", "0",
        ]
        with mock.patch.object(sys, "argv", argv):
            train_main()

    def test_main_end_to_end_cpu_smoke(self):
        """main() completes 1 epoch on tiny train/val manifests and writes outputs."""
        self._run_main()
        self.assertTrue((self.out_dir / "best_checkpoint.pt").is_file())
        self.assertTrue((self.out_dir / "latest_checkpoint.pt").is_file())
        self.assertTrue((self.out_dir / "metrics.json").is_file())
        self.assertTrue((self.out_dir / "config.json").is_file())
        self.assertTrue((self.out_dir / "training_history.json").is_file())

    def test_main_fails_if_scheduler_raises(self):
        """main() propagates errors from ReduceLROnPlateau initialization."""
        with mock.patch(
            "src.models.train_sequence.torch.optim.lr_scheduler.ReduceLROnPlateau",
            side_effect=TypeError("scheduler init failure"),
        ):
            with self.assertRaises(TypeError):
                self._run_main()

    def test_main_fails_if_chunk_info_logging_raises(self):
        """main() propagates errors from get_chunk_info() logging."""
        with mock.patch(
            "src.models.train_sequence.StreamingMultiChunkDataset.get_chunk_info",
            side_effect=AttributeError("chunk info failure"),
        ):
            with self.assertRaises(AttributeError):
                self._run_main()


if __name__ == "__main__":
    unittest.main()
