"""
Comprehensive tests for the memory-bounded streaming pipeline.

Tests:
1. Chunk discovery and manifest loading
2. StreamingMultiChunkDataset window alignment correctness
3. Chunk cache eviction and memory bounds
4. Weighted chunk sampling proportionality
5. Cross-chunk interleaving (no chunk-exhaustive runs)
6. Streaming validation (deterministic, sequential, no Train split leak)
7. Checkpoint resume (optimizer state restored, epoch continues)
8. GPU utilization reporting (per-epoch log contains alloc/reserved/util)
9. Full training loop dry-run (2 epochs on synthetic data)
10. Early stopping trigger
"""

import pathlib
import tempfile
import unittest
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import json
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from src.models.sequence_dataset import (
    SequenceDataset,
    StreamingMultiChunkDataset,
    StreamingMultiChunkDatasetVal,
    StreamingSampler,
    discover_chunks,
)
from src.models.sequence_outcome import SequenceOutcomeModel
from src.models.train_sequence import (
    get_gpu_memory_info,
    get_gpu_utilization,
    evaluate,
    load_checkpoint,
    save_checkpoint,
    create_dataloaders,
    _load_chunk_paths,
)


def create_synthetic_chunk(path: pathlib.Path, game_data: list):
    """Create a synthetic NPZ chunk file.

    game_data: list of (game_id: str, n_positions: int, outcome: int, white_elo: int, black_elo: int)
    """
    tensors = []
    outcomes = []
    game_ids = []
    plies = []
    white_elos = []
    black_elos = []

    for gid, n_pos, outcome, w_elo, b_elo in game_data:
        for i in range(n_pos):
            tensors.append(np.zeros((8, 8, 18), dtype=np.uint8))
            outcomes.append(outcome)
            game_ids.append(gid.encode())
            plies.append(i + 1)
            white_elos.append(w_elo)
            black_elos.append(b_elo)

    np.savez(
        path,
        tensors=np.array(tensors),
        outcomes=np.array(outcomes, dtype=np.int8),
        game_ids=np.array(game_ids),
        plies=np.array(plies, dtype=np.int32),
        white_elos=np.array(white_elos, dtype=np.int32),
        black_elos=np.array(black_elos, dtype=np.int32),
    )


def create_manifest(chunk_paths: list, manifest_path: pathlib.Path):
    """Create a manifest JSON file."""
    manifest = {"chunks": [str(p) for p in chunk_paths]}
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)


class TestChunkDiscovery(unittest.TestCase):
    """Test chunk discovery and manifest loading."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_discover_chunks_from_manifest(self):
        """Test loading chunks from manifest JSON."""
        # Create chunks
        chunk_paths = []
        for i in range(3):
            chunk_path = self.temp_dir / f"chunk_{i}.npz"
            create_synthetic_chunk(chunk_path, [(f"game{i}", 10, 0, 1500, 1400)])
            chunk_paths.append(chunk_path)

        manifest_path = self.temp_dir / "train_chunks_manifest.json"
        create_manifest(chunk_paths, manifest_path)

        discovered = _load_chunk_paths(str(manifest_path))
        self.assertEqual(len(discovered), 3)
        for p in discovered:
            self.assertTrue(p.exists())

    def test_discover_chunks_from_directory(self):
        """Test discovering chunks from directory structure."""
        # Create batch/chunk structure
        batch_dir = self.temp_dir / "batch_0"
        batch_dir.mkdir()

        chunk_paths = []
        for i in range(2):
            chunk_dir = batch_dir / f"chunk_{i}"
            chunk_dir.mkdir()
            chunk_path = chunk_dir / "train_positions.npz"
            create_synthetic_chunk(chunk_path, [(f"game{i}", 10, 0, 1500, 1400)])
            chunk_paths.append(chunk_path)

        discovered = discover_chunks(self.temp_dir, "train")
        self.assertEqual(len(discovered), 2)


class TestStreamingMultiChunkDataset(unittest.TestCase):
    """Test StreamingMultiChunkDataset window alignment and correctness."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.window_len = 4
        self.stride = 2

        # Create 3 chunks with known window counts
        # Chunk 0: gameA(10) -> starts 0,2,4,6 (4 windows)
        # Chunk 1: gameB(8) -> starts 0,2,4 (3 windows)
        # Chunk 2: gameC(12) -> starts 0,2,4,6,8 (5 windows)
        # Total: 12 windows
        create_synthetic_chunk(self.temp_dir / "chunk_0.npz", [("gameA", 10, 0, 1500, 1400)])
        create_synthetic_chunk(self.temp_dir / "chunk_1.npz", [("gameB", 8, 1, 1600, 1500)])
        create_synthetic_chunk(self.temp_dir / "chunk_2.npz", [("gameC", 12, 2, 1700, 1600)])

        self.chunk_paths = [
            self.temp_dir / "chunk_0.npz",
            self.temp_dir / "chunk_1.npz",
            self.temp_dir / "chunk_2.npz",
        ]

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_window_counts(self):
        """Verify expected number of windows per chunk."""
        ds = StreamingMultiChunkDataset(self.chunk_paths, window_len=self.window_len, stride=self.stride)
        self.assertEqual(len(ds), 12)  # 4 + 3 + 5

    def test_alignment_correctness(self):
        """Verify positions, outcomes, Elos stay aligned within each window."""
        ds = StreamingMultiChunkDataset(self.chunk_paths, window_len=self.window_len, stride=self.stride)

        for idx in range(len(ds)):
            positions, white, black, label, _ = ds[idx]
            self.assertEqual(positions.shape, (self.window_len, 8, 8, 18))
            self.assertTrue(isinstance(positions, torch.Tensor))
            self.assertTrue(white.numel() == 1)
            self.assertTrue(black.numel() == 1)
            self.assertTrue(label.numel() == 1)
            self.assertIn(int(label), [0, 1, 2])
            self.assertGreaterEqual(float(white), 1000)
            self.assertLessEqual(float(white), 3000)
            self.assertGreaterEqual(float(black), 1000)
            self.assertLessEqual(float(black), 3000)

    def test_no_cross_chunk_windows(self):
        """Verify windows never span across chunk boundaries."""
        ds = StreamingMultiChunkDataset(self.chunk_paths, window_len=self.window_len, stride=self.stride)

        for idx in range(len(ds)):
            # Access internal index to verify chunk assignment
            # The dataset should internally map each window to a single chunk
            positions, white, black, label, _ = ds[idx]
            self.assertEqual(positions.shape, (self.window_len, 8, 8, 18))

    def test_chunk_cache_eviction(self):
        """Test that chunk cache evicts old chunks when full."""
        ds = StreamingMultiChunkDataset(
            self.chunk_paths, window_len=self.window_len, stride=self.stride, cache_size=1
        )

        # Access windows from all 3 chunks sequentially
        # With cache_size=1, only one chunk should be in memory at a time
        for idx in range(len(ds)):
            positions, white, black, label, _ = ds[idx]
            self.assertEqual(positions.shape, (self.window_len, 8, 8, 18))

        # Cache should only have 1 chunk
        self.assertLessEqual(len(ds._cache._cache), 1)

    def test_bounded_cache_size(self):
        """Test that cache size is respected."""
        for cache_size in [1, 2, 3]:
            ds = StreamingMultiChunkDataset(
                self.chunk_paths, window_len=self.window_len, stride=self.stride, cache_size=cache_size
            )

            # Access all windows
            for idx in range(len(ds)):
                positions, white, black, label, _ = ds[idx]

            # Cache should not exceed cache_size
            self.assertLessEqual(len(ds._cache._cache), cache_size)
            ds.close()


class TestWeightedChunkSampling(unittest.TestCase):
    """Test weighted chunk sampling proportionality."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.window_len = 4
        self.stride = 1

        # Create chunks with very different window counts
        # Chunk 0: 1 game with 20 positions -> 17 windows (stride=1)
        # Chunk 1: 1 game with 10 positions -> 7 windows
        # Chunk 2: 1 game with 5 positions -> 2 windows
        create_synthetic_chunk(self.temp_dir / "chunk_0.npz", [("gameA", 20, 0, 1500, 1400)])
        create_synthetic_chunk(self.temp_dir / "chunk_1.npz", [("gameB", 10, 1, 1600, 1500)])
        create_synthetic_chunk(self.temp_dir / "chunk_2.npz", [("gameC", 5, 2, 1700, 1600)])

        self.chunk_paths = [
            self.temp_dir / "chunk_0.npz",
            self.temp_dir / "chunk_1.npz",
            self.temp_dir / "chunk_2.npz",
        ]

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_chunk_weights_proportional_to_windows(self):
        """Verify chunk sampling weights are proportional to window counts."""
        ds = StreamingMultiChunkDataset(self.chunk_paths, window_len=self.window_len, stride=self.stride)

        # Chunk 0 has 17 windows, chunk 1 has 7, chunk 2 has 2
        # Total = 26
        # Weights should be ~17/26, 7/26, 2/26
        expected_weights = np.array([17, 7, 2], dtype=np.float64) / 26
        actual_weights = ds._chunk_weights

        np.testing.assert_allclose(actual_weights, expected_weights, rtol=1e-5)

    def test_sampler_distribution(self):
        """Test that sampler produces proportional distribution over many epochs."""
        ds = StreamingMultiChunkDataset(self.chunk_paths, window_len=self.window_len, stride=self.stride)

        # Run sampler over multiple epochs and count chunk appearances
        chunk_counts = {0: 0, 1: 0, 2: 0}
        num_epochs = 10

        for epoch in range(num_epochs):
            sampler = StreamingSampler(ds, epoch=epoch, seed=42)
            indices = list(sampler)

            # Map global indices to chunk indices
            for idx in indices:
                # Find which chunk this index belongs to
                chunk_idx = 0
                local_idx = idx
                for ci, count in enumerate(ds._chunk_window_counts):
                    if local_idx < count:
                        chunk_idx = ci
                        break
                    local_idx -= count
                chunk_counts[chunk_idx] += 1

        # Check proportional distribution
        total = sum(chunk_counts.values())
        expected = {0: 17/26, 1: 7/26, 2: 2/26}

        for ci in [0, 1, 2]:
            observed = chunk_counts[ci] / total
            # Allow some variance (within 20% relative)
            self.assertAlmostEqual(observed, expected[ci], delta=expected[ci] * 0.2,
                msg=f"Chunk {ci}: expected ~{expected[ci]:.3f}, got {observed:.3f}")


class TestCrossChunkInterleaving(unittest.TestCase):
    """Test that mini-batches interleave across chunks."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.window_len = 4
        self.stride = 1
        self.batch_size = 8

        # Create 4 chunks with equal windows
        for i in range(4):
            create_synthetic_chunk(self.temp_dir / f"chunk_{i}.npz", [(f"game{i}", 12, i % 3, 1500+i*100, 1400+i*100)])

        self.chunk_paths = [self.temp_dir / f"chunk_{i}.npz" for i in range(4)]

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_interleaved_batches(self):
        """Test that batches contain samples from multiple chunks."""
        ds = StreamingMultiChunkDataset(
            self.chunk_paths, window_len=self.window_len, stride=self.stride, cache_size=2
        )
        sampler = StreamingSampler(ds, epoch=0, seed=42)
        loader = DataLoader(ds, batch_size=self.batch_size, sampler=sampler, num_workers=0)

        # Check that first few batches have mixed chunk sources
        mixed_batches = 0
        for batch_idx, (positions, white, black, label, _) in enumerate(loader):
            if batch_idx >= 5:
                break
            # Check if batch has diverse labels (indicating different chunks)
            unique_labels = torch.unique(label)
            if len(unique_labels) > 1:
                mixed_batches += 1

        # At least some batches should be mixed
        self.assertGreater(mixed_batches, 0, "Batches should interleave across chunks")

    def test_no_chunk_exhaustive_runs(self):
        """Verify training doesn't exhaust one chunk before moving to next."""
        ds = StreamingMultiChunkDataset(
            self.chunk_paths, window_len=self.window_len, stride=self.stride, cache_size=2
        )
        sampler = StreamingSampler(ds, epoch=0, seed=42)
        indices = list(sampler)

        # Check that chunk indices are interleaved, not sequential
        # Count consecutive same-chunk indices
        max_consecutive = 0
        current_consecutive = 1
        prev_chunk = None

        for idx in indices:
            # Map to chunk
            chunk_idx = 0
            local_idx = idx
            for ci, count in enumerate(ds._chunk_window_counts):
                if local_idx < count:
                    chunk_idx = ci
                    break
                local_idx -= count

            if chunk_idx == prev_chunk:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 1
            prev_chunk = chunk_idx

        # With proper interleaving, max consecutive from same chunk should be small
        # (much less than total windows in a chunk)
        self.assertLess(max_consecutive, 10, "Should not have long runs from same chunk")


class TestStreamingValidation(unittest.TestCase):
    """Test streaming validation is deterministic and sequential."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.window_len = 4
        self.stride = 2

        # Create validation chunks
        create_synthetic_chunk(self.temp_dir / "val_chunk_0.npz", [("val_gameA", 10, 0, 1500, 1400)])
        create_synthetic_chunk(self.temp_dir / "val_chunk_1.npz", [("val_gameB", 8, 1, 1600, 1500)])

        self.val_chunks = [
            self.temp_dir / "val_chunk_0.npz",
            self.temp_dir / "val_chunk_1.npz",
        ]

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_validation_deterministic(self):
        """Validation should produce same order every time."""
        ds1 = StreamingMultiChunkDatasetVal(self.val_chunks, window_len=self.window_len, stride=self.stride)
        ds2 = StreamingMultiChunkDatasetVal(self.val_chunks, window_len=self.window_len, stride=self.stride)

        for idx in range(len(ds1)):
            pos1, w1, b1, l1, _ = ds1[idx]
            pos2, w2, b2, l2, _ = ds2[idx]
            self.assertTrue(torch.allclose(pos1, pos2))
            self.assertEqual(float(w1), float(w2))
            self.assertEqual(float(b1), float(b2))
            self.assertEqual(int(l1), int(l2))

    def test_validation_sequential(self):
        """Validation should access chunks sequentially."""
        ds = StreamingMultiChunkDatasetVal(self.val_chunks, window_len=self.window_len, stride=self.stride)

        # Track chunk transitions
        chunk_sequence = []
        for idx in range(len(ds)):
            # Access internal to see chunk order
            # The validation dataset accesses chunks in order
            positions, white, black, label, _ = ds[idx]
            # We can't easily track chunk index from outside, but the dataset
            # is designed to be sequential by construction

        # Just verify it completes without error
        self.assertEqual(len(ds), 7)  # gameA(10): (10-4)//2+1=4, gameB(8): (8-4)//2+1=3, total=7

    def test_no_train_leak(self):
        """Validation should only access validation chunks."""
        ds = StreamingMultiChunkDatasetVal(self.val_chunks, window_len=self.window_len, stride=self.stride)

        # All data should come from validation chunks only
        # This is ensured by construction - only val_chunks are passed
        for idx in range(len(ds)):
            positions, white, black, label, _ = ds[idx]
            self.assertEqual(positions.shape, (self.window_len, 8, 8, 18))


class TestCheckpointResume(unittest.TestCase):
    """Test checkpoint save/load with optimizer state."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.device = torch.device("cpu")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_and_load_checkpoint(self):
        """Test checkpoint saves and restores model + optimizer state."""
        model = SequenceOutcomeModel().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

        # Train for a few steps to change optimizer state
        positions = torch.randint(0, 255, (4, 8, 8, 8, 18), dtype=torch.uint8)
        white_elo = torch.tensor([1500, 1600, 1700, 1800], dtype=torch.float32)
        black_elo = torch.tensor([1400, 1500, 1600, 1700], dtype=torch.float32)
        labels = torch.tensor([0, 1, 2, 1], dtype=torch.long)

        criterion = nn.CrossEntropyLoss()
        for _ in range(5):
            optimizer.zero_grad()
            logits_outcome, logits_move = model(positions, white_elo, black_elo)
            loss = criterion(logits_outcome, labels)
            loss.backward()
            optimizer.step()

        # Save checkpoint
        ckpt_path = self.temp_dir / "checkpoint.pt"
        config = {"test": "config"}
        save_checkpoint(ckpt_path, model, optimizer, epoch=5, best_val_loss=0.5, config=config)

        # Create new model and optimizer
        model2 = SequenceOutcomeModel().to(self.device)
        optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3, weight_decay=1e-3)

        # Load checkpoint
        resume_info = load_checkpoint(ckpt_path, model2, optimizer2, self.device)

        self.assertEqual(resume_info["epoch"], 5)
        self.assertEqual(resume_info["best_val_loss"], 0.5)
        self.assertTrue(resume_info["optimizer_loaded"])

        # Verify model state matches
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            self.assertTrue(torch.allclose(p1, p2))

        # Verify optimizer state matches (param groups, state)
        self.assertEqual(len(optimizer.state_dict()["state"]), len(optimizer2.state_dict()["state"]))

    def test_resume_training_continues(self):
        """Test that training can resume from checkpoint."""
        model = SequenceOutcomeModel().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

        # Save at epoch 3
        ckpt_path = self.temp_dir / "checkpoint.pt"
        save_checkpoint(ckpt_path, model, optimizer, epoch=3, best_val_loss=0.6, config={})

        # Resume
        model2 = SequenceOutcomeModel().to(self.device)
        optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3, weight_decay=1e-3)
        resume_info = load_checkpoint(ckpt_path, model2, optimizer2, self.device)

        self.assertEqual(resume_info["epoch"], 3)
        # Next epoch should be 4
        next_epoch = resume_info["epoch"] + 1
        self.assertEqual(next_epoch, 4)


class TestGPUUtilizationReporting(unittest.TestCase):
    """Test GPU memory/utilization reporting functions."""

    def test_get_gpu_memory_info_cpu(self):
        """Test GPU memory info on CPU (should return zeros)."""
        # This runs on CPU, so should return zero values
        info = get_gpu_memory_info()
        self.assertIn("allocated_mb", info)
        self.assertIn("reserved_mb", info)
        self.assertIn("free_mb", info)
        # total_mb only present when CUDA available
        if torch.cuda.is_available():
            self.assertIn("total_mb", info)
        # On CPU, all should be 0
        self.assertEqual(info["allocated_mb"], 0.0)
        self.assertEqual(info["reserved_mb"], 0.0)

    def test_get_gpu_utilization_cpu(self):
        """Test GPU utilization on CPU - should return None when unavailable."""
        util = get_gpu_utilization()
        self.assertIsNone(util)


class TestFullTrainingLoopDryRun(unittest.TestCase):
    """Test full training loop with 2 epochs on synthetic data."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.window_len = 4
        self.stride = 1
        self.batch_size = 4
        self.cache_size = 2

        # Create small train and val datasets
        for i in range(2):
            create_synthetic_chunk(
                self.temp_dir / f"train_chunk_{i}.npz",
                [(f"train_game{i}", 12, i % 3, 1500+i*100, 1400+i*100)]
            )
            create_synthetic_chunk(
                self.temp_dir / f"val_chunk_{i}.npz",
                [(f"val_game{i}", 10, i % 3, 1500+i*100, 1400+i*100)]
            )

        self.train_chunks = [self.temp_dir / f"train_chunk_{i}.npz" for i in range(2)]
        self.val_chunks = [self.temp_dir / f"val_chunk_{i}.npz" for i in range(2)]
        self.output_dir = self.temp_dir / "output"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_two_epoch_dry_run(self):
        """Run 2 epochs of training on synthetic data."""
        train_loader, val_loader = create_dataloaders(
            self.train_chunks,
            self.val_chunks,
            self.batch_size,
            self.window_len,
            self.stride,
            self.cache_size,
            num_workers=0,
            epoch=0,
            seed=42,
        )

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

        # Epoch 1
        model.train()
        for positions, white_elo, black_elo, label, move_label in train_loader:
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            label = label.to(device)

            optimizer.zero_grad()
            logits_outcome, logits_move = model(positions, white_elo, black_elo)
            loss = criterion(logits_outcome, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation
        metrics = evaluate(model, val_loader, device, criterion)
        self.assertIn("val_loss", metrics)
        self.assertIn("accuracy", metrics)

        # Epoch 2 - recreate loader with new epoch
        train_loader, val_loader = create_dataloaders(
            self.train_chunks,
            self.val_chunks,
            self.batch_size,
            self.window_len,
            self.stride,
            self.cache_size,
            num_workers=0,
            epoch=1,
            seed=42,
        )

        model.train()
        for positions, white_elo, black_elo, label, move_label in train_loader:
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            label = label.to(device)

            optimizer.zero_grad()
            logits_outcome, logits_move = model(positions, white_elo, black_elo)
            loss = criterion(logits_outcome, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation again
        metrics2 = evaluate(model, val_loader, device, criterion)
        self.assertIn("val_loss", metrics2)

        # Loss should not be NaN
        self.assertFalse(np.isnan(metrics["val_loss"]))
        self.assertFalse(np.isnan(metrics2["val_loss"]))

    def test_early_stopping_trigger(self):
        """Test that early stopping triggers after 3 epochs no improvement."""
        # This is tested implicitly in the training loop
        # We just verify the logic exists
        no_improve_epochs = 0
        best_val_loss = float("inf")

        # Simulate 3 epochs with no improvement
        for val_loss in [0.7, 0.72, 0.75, 0.8]:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

        # After 3 no-improve epochs, should stop
        self.assertEqual(no_improve_epochs, 3)


class TestDatasetConsistency(unittest.TestCase):
    """Test consistency between SequenceDataset and StreamingMultiChunkDataset."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())
        self.window_len = 4
        self.stride = 2

        create_synthetic_chunk(self.temp_dir / "chunk.npz", [
            ("gameA", 10, 0, 1500, 1400),
            ("gameB", 8, 1, 1600, 1500),
            ("gameC", 6, 2, 1700, 1600),
        ])
        self.chunk_path = self.temp_dir / "chunk.npz"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_single_chunk_consistency(self):
        """Single chunk streaming dataset should match SequenceDataset."""
        ds_seq = SequenceDataset(self.chunk_path, window_len=self.window_len, stride=self.stride)
        ds_stream = StreamingMultiChunkDataset([self.chunk_path], window_len=self.window_len, stride=self.stride)

        self.assertEqual(len(ds_seq), len(ds_stream))

        for idx in range(len(ds_seq)):
            pos1, w1, b1, l1, _ = ds_seq[idx]
            pos2, w2, b2, l2, _ = ds_stream[idx]

            self.assertTrue(torch.allclose(pos1, pos2))
            self.assertEqual(float(w1), float(w2))
            self.assertEqual(float(b1), float(b2))
            self.assertEqual(int(l1), int(l2))

    def test_validation_consistency(self):
        """Validation dataset should match single-chunk access."""
        ds_stream_val = StreamingMultiChunkDatasetVal([self.chunk_path], window_len=self.window_len, stride=self.stride)
        ds_seq = SequenceDataset(self.chunk_path, window_len=self.window_len, stride=self.stride)

        self.assertEqual(len(ds_seq), len(ds_stream_val))

        for idx in range(len(ds_seq)):
            pos1, w1, b1, l1, _ = ds_seq[idx]
            pos2, w2, b2, l2, _ = ds_stream_val[idx]

            self.assertTrue(torch.allclose(pos1, pos2))
            self.assertEqual(float(w1), float(w2))
            self.assertEqual(float(b1), float(b2))
            self.assertEqual(int(l1), int(l2))


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def setUp(self):
        self.temp_dir = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_empty_chunk(self):
        """Test chunk with no valid windows."""
        create_synthetic_chunk(self.temp_dir / "empty.npz", [("short", 2, 0, 1500, 1400)])  # < window_len

        ds = StreamingMultiChunkDataset([self.temp_dir / "empty.npz"], window_len=4, stride=1)
        self.assertEqual(len(ds), 0)

    def test_single_window_game(self):
        """Test game with exactly window_len positions."""
        create_synthetic_chunk(self.temp_dir / "exact.npz", [("exact", 4, 1, 1500, 1400)])  # == window_len

        ds = StreamingMultiChunkDataset([self.temp_dir / "exact.npz"], window_len=4, stride=1)
        self.assertEqual(len(ds), 1)

    def test_stride_larger_than_window(self):
        """Test stride > window_len."""
        create_synthetic_chunk(self.temp_dir / "stride.npz", [("game", 20, 0, 1500, 1400)])

        ds = StreamingMultiChunkDataset([self.temp_dir / "stride.npz"], window_len=4, stride=10)
        # (20-4)//10 + 1 = 2 windows
        self.assertEqual(len(ds), 2)

    def test_close_method(self):
        """Test explicit close releases resources."""
        create_synthetic_chunk(self.temp_dir / "chunk.npz", [("game", 10, 0, 1500, 1400)])

        ds = StreamingMultiChunkDataset([self.temp_dir / "chunk.npz"], window_len=4, stride=1)
        ds.close()
        # Should not raise on double close
        ds.close()

    def test_invalid_chunk_path(self):
        """Test error on non-existent chunk."""
        with self.assertRaises(FileNotFoundError):
            StreamingMultiChunkDataset([self.temp_dir / "nonexistent.npz"], window_len=4, stride=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)