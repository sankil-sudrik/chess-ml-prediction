"""Tests for epoch-based train sampling, fixed val subset, cache bounds, and test-split isolation."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from src.models.sequence_dataset import StreamingMultiChunkDataset, discover_chunks
from src.models.train_sequence import create_dataloaders


def _make_synthetic_npz(path: pathlib.Path, num_games: int = 4, plies_per_game: int = 12) -> None:
    """Create a synthetic *_positions.npz file with valid shapes and dtypes."""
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


class TestSamplingAndCache(unittest.TestCase):
    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.train_chunks = []
        self.val_chunks = []
        for i in range(3):
            tp = self.temp_dir / f"chunk_{i}" / "train_positions.npz"
            tp.parent.mkdir(parents=True, exist_ok=True)
            _make_synthetic_npz(tp, num_games=4, plies_per_game=12)
            self.train_chunks.append(tp)

            vp = self.temp_dir / f"chunk_{i}" / "val_positions.npz"
            _make_synthetic_npz(vp, num_games=3, plies_per_game=12)
            self.val_chunks.append(vp)

            # Also create a test_positions.npz in the same directory to verify isolation
            test_p = self.temp_dir / f"chunk_{i}" / "test_positions.npz"
            _make_synthetic_npz(test_p, num_games=2, plies_per_game=12)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_different_epochs_same_seed_produce_different_train_slices(self):
        """Two epochs with the same seed produce different train slices."""
        loader0, val0 = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=0, seed=42,
            train_sample_frac=0.25, val_max_windows=200000,
        )
        loader1, val1 = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=1, seed=42,
            train_sample_frac=0.25, val_max_windows=200000,
        )
        try:
            slice0 = list(loader0.sampler)
            slice1 = list(loader1.sampler)
            self.assertEqual(len(slice0), len(slice1))
            self.assertGreater(len(slice0), 0)
            self.assertLess(len(slice0), len(loader0.dataset))
            self.assertNotEqual(slice0, slice1)
        finally:
            loader0.dataset.close()
            val0.dataset.close()
            loader1.dataset.close()
            val1.dataset.close()

    def test_same_seed_and_epoch_produce_identical_train_slices(self):
        """The same seed and epoch produce identical train slices."""
        loader_a, val_a = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=3, seed=123,
            train_sample_frac=0.25, val_max_windows=200000,
        )
        loader_b, val_b = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=3, seed=123,
            train_sample_frac=0.25, val_max_windows=200000,
        )
        try:
            self.assertEqual(list(loader_a.sampler), list(loader_b.sampler))
        finally:
            loader_a.dataset.close()
            val_a.dataset.close()
            loader_b.dataset.close()
            val_b.dataset.close()

    def test_val_subset_identical_across_epochs(self):
        """The val subset is identical across epochs and bounded by val_max_windows."""
        _, val0 = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=0, seed=42,
            train_sample_frac=0.10, val_max_windows=10,
        )
        _, val1 = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=5, seed=42,
            train_sample_frac=0.10, val_max_windows=10,
        )
        try:
            indices0 = list(val0.sampler)
            indices1 = list(val1.sampler)
            self.assertEqual(len(indices0), 10)
            self.assertEqual(indices0, indices1)
        finally:
            val0.dataset.close()
            val1.dataset.close()

    def test_no_test_path_ever_loaded(self):
        """No path containing 'test' is ever loaded during discovery or dataloader iteration."""
        discovered_train = discover_chunks(self.temp_dir, "train")
        discovered_val = discover_chunks(self.temp_dir, "val")
        for p in discovered_train + discovered_val:
            self.assertNotIn("test", str(p).lower())

        loaded_paths = []
        orig_np_load = np.load

        def tracking_load(file, *args, **kwargs):
            loaded_paths.append(str(file))
            return orig_np_load(file, *args, **kwargs)

        with mock.patch("src.models.sequence_dataset.np.load", side_effect=tracking_load):
            train_loader, val_loader = create_dataloaders(
                discovered_train, discovered_val,
                batch_size=4, window_len=4, stride=1,
                cache_size=2, num_workers=0, epoch=0, seed=42,
                train_sample_frac=0.5, val_max_windows=10,
            )
            try:
                for _ in train_loader:
                    pass
                for _ in val_loader:
                    pass
            finally:
                train_loader.dataset.close()
                val_loader.dataset.close()

        self.assertGreater(len(loaded_paths), 0)
        for lp in loaded_paths:
            self.assertNotIn("test", lp.lower())

    def test_train_sample_frac_one_uses_all_windows(self):
        """--train_sample_frac 1.0 uses all train windows."""
        train_loader, val_loader = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=0, seed=42,
            train_sample_frac=1.0, val_max_windows=200000,
        )
        try:
            total_windows = len(train_loader.dataset)
            sampled_indices = list(train_loader.sampler)
            self.assertEqual(len(sampled_indices), total_windows)
            self.assertEqual(set(sampled_indices), set(range(total_windows)))
        finally:
            train_loader.dataset.close()
            val_loader.dataset.close()

    def test_train_holds_one_chunk_while_val_keeps_cache_size(self):
        """Train pipeline holds only 1 chunk in memory at a time; val keeps cache_size."""
        train_loader, val_loader = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=0, seed=42,
            train_sample_frac=0.5, val_max_windows=200000,
        )
        try:
            self.assertEqual(train_loader.dataset.cache_size, 1)
            self.assertEqual(train_loader.dataset._cache.max_chunks, 1)
            self.assertEqual(val_loader.dataset.cache_size, 2)
            self.assertEqual(val_loader.dataset._cache.max_chunks, 2)
        finally:
            train_loader.dataset.close()
            val_loader.dataset.close()

    def test_cli_flags_and_defaults(self):
        """Verify --train_sample_frac, --val_max_windows, and --cache_size CLI flags exist."""
        res = subprocess.run(
            [sys.executable, "-m", "src.models.train_sequence", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--train_sample_frac", res.stdout)
        self.assertIn("--val_max_windows", res.stdout)
        self.assertIn("--cache_size", res.stdout)

    def test_sample_frac_010_emits_exact_num_samples_and_unique_indices(self):
        """With sample_frac=0.10, emitted indices count equals num_samples and all indices are unique."""
        train_loader, val_loader = create_dataloaders(
            self.train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=0, seed=42,
            train_sample_frac=0.10, val_max_windows=200000,
        )
        try:
            indices = list(train_loader.sampler)
            self.assertEqual(len(indices), train_loader.sampler.num_samples)
            self.assertEqual(len(indices), len(train_loader.sampler))
            self.assertEqual(len(set(indices)), len(indices))
        finally:
            train_loader.dataset.close()
            val_loader.dataset.close()

    def test_contiguous_chunks_minimize_chunk_changes(self):
        """With cache_size=1 and sample_frac=0.10, chunk changes <= number of chunks in epoch."""
        # Build 5 larger chunks so num_samples (~50) >> num_chunks (5)
        many_train_chunks = []
        for i in range(5):
            tp = self.temp_dir / f"big_chunk_{i}" / "train_positions.npz"
            tp.parent.mkdir(parents=True, exist_ok=True)
            _make_synthetic_npz(tp, num_games=10, plies_per_game=14)
            many_train_chunks.append(tp)

        load_calls = []
        orig_np_load = np.load

        def counting_load(file, *args, **kwargs):
            load_calls.append(str(file))
            return orig_np_load(file, *args, **kwargs)

        train_loader, val_loader = create_dataloaders(
            many_train_chunks, self.val_chunks,
            batch_size=4, window_len=4, stride=1,
            cache_size=2, num_workers=0, epoch=0, seed=42,
            train_sample_frac=0.10, val_max_windows=200000,
        )
        try:
            self.assertEqual(train_loader.dataset.cache_size, 1)
            indices = list(train_loader.sampler)
            chunk_counts = train_loader.dataset._chunk_window_counts

            # Map each emitted global index to its chunk index
            chunk_seq = []
            for idx in indices:
                rem = idx
                for ci, count in enumerate(chunk_counts):
                    if rem < count:
                        chunk_seq.append(ci)
                        break
                    rem -= count

            chunk_changes = sum(
                1 for a, b in zip(chunk_seq, chunk_seq[1:]) if a != b
            )
            chunks_in_epoch = len(set(chunk_seq))
            print(f"chunk_changes={chunk_changes}, chunks_in_epoch={chunks_in_epoch}, num_samples={len(indices)}")

            self.assertGreater(len(indices), chunks_in_epoch * 5)
            self.assertLessEqual(chunk_changes, chunks_in_epoch)

            # Also verify actual np.load calls during full DataLoader iteration with cache_size=1
            # Only count chunk data loads (.npz files), not move label cache loads (.moves.npy)
            def counting_chunk_load(file, *args, **kwargs):
                if str(file).endswith(".npz"):
                    load_calls.append(str(file))
                return orig_np_load(file, *args, **kwargs)

            with mock.patch("src.models.sequence_dataset.np.load", side_effect=counting_chunk_load):
                for _ in train_loader:
                    pass
            self.assertLessEqual(len(load_calls), chunks_in_epoch)
        finally:
            train_loader.dataset.close()
            val_loader.dataset.close()

    def test_get_chunk_info_and_sample_chunk_helper(self):
        """get_chunk_info() and _sample_chunk() use self.chunk_paths without AttributeError."""
        ds = StreamingMultiChunkDataset(
            self.train_chunks,
            window_len=4,
            stride=1,
            cache_size=1,
        )
        try:
            info = ds.get_chunk_info()
            self.assertEqual(len(info), len(self.train_chunks))
            for idx, entry in enumerate(info):
                self.assertEqual(set(entry.keys()), {"path", "num_windows", "weight"})
                self.assertEqual(entry["path"], str(self.train_chunks[idx]))
                self.assertGreater(entry["num_windows"], 0)
                self.assertGreater(entry["weight"], 0.0)
            self.assertAlmostEqual(sum(e["weight"] for e in info), 1.0, places=6)

            rng = np.random.default_rng(42)
            sampled = ds._sample_chunk(rng)
            self.assertIsInstance(sampled, int)
            self.assertGreaterEqual(sampled, 0)
            self.assertLess(sampled, len(self.train_chunks))
        finally:
            ds.close()


if __name__ == "__main__":
    unittest.main()
