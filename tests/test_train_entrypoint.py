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
import torch

from src.models.train_sequence import main as train_main
from src.models.sequence_outcome import SequenceOutcomeModel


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

    def test_init_weights_loads_checkpoint(self):
        """--init_weights loads model weights from checkpoint (strict=False)."""
        # First, run a quick training to produce a checkpoint
        self._run_main()
        ckpt_path = self.out_dir / "latest_checkpoint.pt"

        # Create a fresh output dir for the init_weights test
        out_dir2 = self.temp_dir / "run_out2"

        argv = [
            "train_sequence.py",
            "--train_npz", str(self.train_manifest),
            "--val_npz", str(self.val_manifest),
            "--output_dir", str(out_dir2),
            "--epochs", "1",
            "--batch_size", "4",
            "--window_len", "4",
            "--stride", "2",
            "--train_sample_frac", "0.5",
            "--val_max_windows", "50",
            "--device", "cpu",
            "--precision", "fp32",
            "--num_workers", "0",
            "--init_weights", str(ckpt_path),
        ]
        with mock.patch.object(sys, "argv", argv):
            train_main()

        # Should complete and save new checkpoints
        self.assertTrue((out_dir2 / "best_checkpoint.pt").is_file())
        self.assertTrue((out_dir2 / "latest_checkpoint.pt").is_file())

    def test_init_weights_rejects_unexpected_keys(self):
        """--init_weights rejects checkpoints with unexpected keys."""
        # Create a dummy checkpoint with extra keys
        import torch
        model = SequenceOutcomeModel()
        ckpt_path = self.temp_dir / "bad_checkpoint.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": 0,
            "best_val_loss": float("inf"),
        }, ckpt_path)

        # Manually add an unexpected key
        checkpoint = torch.load(ckpt_path)
        checkpoint["model_state_dict"]["unexpected.key"] = torch.zeros(1)
        torch.save(checkpoint, ckpt_path)

        out_dir2 = self.temp_dir / "run_out2"

        argv = [
            "train_sequence.py",
            "--train_npz", str(self.train_manifest),
            "--val_npz", str(self.val_manifest),
            "--output_dir", str(out_dir2),
            "--epochs", "1",
            "--batch_size", "4",
            "--window_len", "4",
            "--stride", "2",
            "--train_sample_frac", "0.5",
            "--val_max_windows", "50",
            "--device", "cpu",
            "--precision", "fp32",
            "--num_workers", "0",
            "--init_weights", str(ckpt_path),
        ]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(ValueError) as cm:
                train_main()
        self.assertIn("Unexpected keys", str(cm.exception))

    def test_init_weights_rejects_missing_non_move_head_keys(self):
        """--init_weights rejects checkpoints missing non-move_head keys."""
        # Create a dummy checkpoint missing a critical key
        import torch
        model = SequenceOutcomeModel()
        ckpt_path = self.temp_dir / "bad_checkpoint.pt"
        state_dict = model.state_dict().copy()
        # Remove a non-move_head key
        del state_dict["stem.0.weight"]
        torch.save({
            "model_state_dict": state_dict,
            "epoch": 0,
            "best_val_loss": float("inf"),
        }, ckpt_path)

        out_dir2 = self.temp_dir / "run_out2"

        argv = [
            "train_sequence.py",
            "--train_npz", str(self.train_manifest),
            "--val_npz", str(self.val_manifest),
            "--output_dir", str(out_dir2),
            "--epochs", "1",
            "--batch_size", "4",
            "--window_len", "4",
            "--stride", "2",
            "--train_sample_frac", "0.5",
            "--val_max_windows", "50",
            "--device", "cpu",
            "--precision", "fp32",
            "--num_workers", "0",
            "--init_weights", str(ckpt_path),
        ]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(ValueError) as cm:
                train_main()
        self.assertIn("Missing keys", str(cm.exception))

    def test_init_weights_allows_missing_move_head(self):
        """--init_weights allows missing move_head.* keys."""
        import torch
        model = SequenceOutcomeModel()
        ckpt_path = self.temp_dir / "partial_checkpoint.pt"
        state_dict = model.state_dict().copy()
        # Remove move_head keys (should be allowed)
        for k in list(state_dict.keys()):
            if k.startswith("move_head."):
                del state_dict[k]
        torch.save({
            "model_state_dict": state_dict,
            "epoch": 0,
            "best_val_loss": float("inf"),
        }, ckpt_path)

        out_dir2 = self.temp_dir / "run_out2"

        argv = [
            "train_sequence.py",
            "--train_npz", str(self.train_manifest),
            "--val_npz", str(self.val_manifest),
            "--output_dir", str(out_dir2),
            "--epochs", "1",
            "--batch_size", "4",
            "--window_len", "4",
            "--stride", "2",
            "--train_sample_frac", "0.5",
            "--val_max_windows", "50",
            "--device", "cpu",
            "--precision", "fp32",
            "--num_workers", "0",
            "--init_weights", str(ckpt_path),
        ]
        with mock.patch.object(sys, "argv", argv):
            train_main()  # Should succeed

        self.assertTrue((out_dir2 / "best_checkpoint.pt").is_file())

    def test_spatial_branch_warm_starts_from_old_checkpoint_and_resumes(self):
        """An old checkpoint loads into the new model, which can then resume."""
        import torch
        ckpt_path = self.temp_dir / "old_checkpoint.pt"
        torch.save({
            "model_state_dict": SequenceOutcomeModel().state_dict(),
            "epoch": 0,
            "best_val_loss": float("inf"),
        }, ckpt_path)

        def run(out_dir, epochs, *extra):
            argv = [
                "train_sequence.py",
                "--train_npz", str(self.train_manifest),
                "--val_npz", str(self.val_manifest),
                "--output_dir", str(out_dir),
                "--epochs", str(epochs),
                "--batch_size", "4",
                "--window_len", "4",
                "--stride", "2",
                "--device", "cpu",
                "--precision", "fp32",
                "--spatial_branch", *extra,
            ]
            with mock.patch.object(sys, "argv", argv):
                train_main()

        out = self.temp_dir / "run_spatial"
        run(out, 1, "--init_weights", str(ckpt_path))
        saved = torch.load(out / "best_checkpoint.pt")
        self.assertTrue(saved["config"]["spatial_branch"])
        self.assertTrue(any(k.startswith("spatial.") for k in saved["model_state_dict"]))
        run(out, 2, "--resume", str(out / "latest_checkpoint.pt"))
        self.assertEqual(torch.load(out / "latest_checkpoint.pt")["epoch"], 2)

    def test_init_weights_and_resume_mutually_exclusive(self):
        """--init_weights and --resume cannot be used together."""
        self._run_main()
        ckpt_path = self.out_dir / "latest_checkpoint.pt"

        out_dir2 = self.temp_dir / "run_out2"

        argv = [
            "train_sequence.py",
            "--train_npz", str(self.train_manifest),
            "--val_npz", str(self.val_manifest),
            "--output_dir", str(out_dir2),
            "--epochs", "1",
            "--batch_size", "4",
            "--window_len", "4",
            "--stride", "2",
            "--train_sample_frac", "0.5",
            "--val_max_windows", "50",
            "--device", "cpu",
            "--precision", "fp32",
            "--num_workers", "0",
            "--init_weights", str(ckpt_path),
            "--resume", str(ckpt_path),
        ]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(ValueError) as cm:
                train_main()
        self.assertIn("Cannot use --init_weights and --resume together", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
