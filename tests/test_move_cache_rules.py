"""Tests for move-label cache rules: derivation counting, cache folder selection, and read-only handling."""

import pathlib
import tempfile
import os
import stat
import logging
import sys
from unittest import mock

import numpy as np
import pytest

from src.models.sequence_dataset import (
    StreamingMultiChunkDataset,
    _get_move_cache_dir,
    _make_cache_filename,
    _ensure_cache_dir,
    _load_or_init_move_labels,
    _get_move_label_lazy,
    _ChunkCache,
    _ChunkMetadata,
    MOVE_LABEL_UNCOMPUTED,
)


def _make_synthetic_npz(path: pathlib.Path, num_games: int = 3, plies_per_game: int = 10) -> None:
    """Create a synthetic *_positions.npz file with valid shapes and dtypes."""
    tensors = []
    outcomes = []
    game_ids = []
    plies = []
    white_elos = []
    black_elos = []
    fens = []

    import chess
    for g in range(num_games):
        board = chess.Board()
        gid = f"{path.stem}_g{g}"
        for p in range(plies_per_game):
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            move = legal_moves[np.random.randint(len(legal_moves))]
            board.push(move)

            tensors.append(np.zeros((8, 8, 18), dtype=np.uint8))
            outcomes.append(g % 3)
            game_ids.append(gid.encode())
            plies.append(p + 1)
            white_elos.append(1500 + g * 10)
            black_elos.append(1500 + g * 10)
            fens.append(board.fen())

    np.savez(
        path,
        tensors=np.array(tensors, dtype=np.uint8),
        outcomes=np.array(outcomes, dtype=np.int8),
        game_ids=np.array(game_ids),
        plies=np.array(plies, dtype=np.int32),
        white_elos=np.array(white_elos, dtype=np.int32),
        black_elos=np.array(black_elos, dtype=np.int32),
        fens=np.array(fens, dtype=object),
    )


class TestDerivationCount:
    """Test that lazy derivation computes each distinct window only once."""

    def test_derivation_count_equals_distinct_windows(self):
        """Build a synthetic chunk, request windows with repeats, assert derivation count equals distinct windows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_path = pathlib.Path(tmpdir) / "test_chunk.npz"
            _make_synthetic_npz(chunk_path, num_games=2, plies_per_game=12)

            # Create dataset
            ds = StreamingMultiChunkDataset([chunk_path], window_len=4, stride=1, cache_size=1)

            # Track how many times _get_move_label_lazy computes a new label
            from src.models import sequence_dataset
            call_count = 0
            original_get_lazy = sequence_dataset._get_move_label_lazy

            def counting_get_lazy(move_labels, local_window_idx, chunk_data, window_len,
                                  window_starts, chunk_path, stride, pending_count=None, last_save_time=None):
                nonlocal call_count
                if move_labels[local_window_idx] == sequence_dataset.MOVE_LABEL_UNCOMPUTED:
                    call_count += 1
                return original_get_lazy(move_labels, local_window_idx, chunk_data, window_len,
                                         window_starts, chunk_path, stride, pending_count, last_save_time)

            sequence_dataset._get_move_label_lazy = counting_get_lazy

            try:
                # Request 10 windows, including repeats
                num_windows = len(ds)
                indices = [0, 1, 2, 0, 1, 3, 4, 0, 2, 5]
                indices = [i % num_windows for i in indices]

                for idx in indices:
                    _ = ds[idx]

                # The derivation should only happen for distinct windows requested
                distinct_indices = set(indices)
                assert call_count == len(distinct_indices), \
                    f"Derivation count ({call_count}) != distinct windows requested ({len(distinct_indices)})"
            finally:
                sequence_dataset._get_move_label_lazy = original_get_lazy
                ds.close()


class TestCacheFolderRules:
    """Test cache directory selection rules."""

    def test_move_cache_dir_env_var_used(self, monkeypatch):
        """MOVE_CACHE_DIR environment variable should be used when set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_cache = pathlib.Path(tmpdir) / "custom_cache"
            monkeypatch.setenv("MOVE_CACHE_DIR", str(custom_cache))

            # Remove kaggle dir if it exists to avoid interference
            monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

            cache_dir = _get_move_cache_dir()
            assert cache_dir == custom_cache

    def test_kaggle_cache_used_when_no_env_var(self, monkeypatch):
        """When MOVE_CACHE_DIR not set and /kaggle/working/move_cache exists, use it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a mock kaggle directory
            kaggle_cache = pathlib.Path("/kaggle/working/move_cache")
            kaggle_cache.mkdir(parents=True, exist_ok=True)

            monkeypatch.delenv("MOVE_CACHE_DIR", raising=False)

            cache_dir = _get_move_cache_dir()
            # Since we created the kaggle path, it should be used
            assert cache_dir == pathlib.Path("/kaggle/working/move_cache")

            # Clean up
            try:
                kaggle_cache.rmdir()
            except Exception:
                pass

    def test_local_cache_used_when_neither_env_nor_kaggle(self, monkeypatch):
        """When neither MOVE_CACHE_DIR nor kaggle cache exists, use .move_cache in repo."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Ensure kaggle path doesn't exist
            kaggle_cache = pathlib.Path("/kaggle/working/move_cache")
            if kaggle_cache.exists():
                try:
                    kaggle_cache.rmdir()
                except Exception:
                    pass

            monkeypatch.delenv("MOVE_CACHE_DIR", raising=False)

            # Mock repo root to be our temp dir
            original_resolve = pathlib.Path.resolve

            def mock_resolve(self):
                if "sequence_dataset.py" in str(self):
                    return pathlib.Path(tmpdir) / "src" / "models" / "sequence_dataset.py"
                return original_resolve(self)

            monkeypatch.setattr(pathlib.Path, "resolve", mock_resolve)

            cache_dir = _get_move_cache_dir()
            expected = pathlib.Path(tmpdir) / ".move_cache"
            assert cache_dir == expected


class TestReadOnlyCacheFolder:
    """Test that cache write failures don't crash training and log warnings."""

    def test_cache_write_failure_logs_warning_and_continues(self, caplog, monkeypatch):
        """If np.save fails, training-style reads still return correct labels and log exactly one warning."""
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_path = pathlib.Path(tmpdir) / "test_chunk.npz"
            _make_synthetic_npz(chunk_path, num_games=2, plies_per_game=10)

            cache_dir = pathlib.Path(tmpdir) / "move_cache"
            cache_dir.mkdir()
            monkeypatch.setenv("MOVE_CACHE_DIR", str(cache_dir))

            # Make np.save raise OSError for the cache path
            import src.models.sequence_dataset as seq_ds
            original_save = seq_ds.np.save

            def failing_save(path, *args, **kwargs):
                # Only fail for cache files, not for the test's own np.save calls
                # Temp files end with .moves.tmp.{pid}.npy, final files end with .moves.npy
                path_str = str(path)
                if ".moves." in path_str and (path_str.endswith(".moves.npy") or ".moves.tmp." in path_str):
                    raise OSError("Simulated disk write failure")
                return original_save(path, *args, **kwargs)

            monkeypatch.setattr(seq_ds.np, "save", failing_save)

            # Set up logging capture
            caplog.set_level(logging.WARNING, logger="src.models.sequence_dataset")

            # Create dataset and access windows
            ds = StreamingMultiChunkDataset([chunk_path], window_len=4, stride=1, cache_size=1)

            # Get first window (will compute and try to cache)
            positions, white_elo, black_elo, label, move_label = ds[0]

            # Verify we got valid data
            assert positions is not None
            assert isinstance(move_label, int)

            # Close dataset (triggers flush)
            ds.close()

            # Restore np.save
            monkeypatch.setattr(seq_ds.np, "save", original_save)

            # Check that exactly one warning was logged about cache write failure
            warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
            cache_warnings = [msg for msg in warning_messages if "cache" in msg.lower() and ("write" in msg.lower() or "save" in msg.lower() or "writable" in msg.lower())]

            assert len(cache_warnings) == 1, f"Expected 1 cache warning, got {len(cache_warnings)}: {cache_warnings}"

    def test_cache_filename_includes_window_len_and_stride(self):
        """Cache filename should include window_len and stride to avoid collisions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_path = pathlib.Path(tmpdir) / "test_chunk.npz"
            _make_synthetic_npz(chunk_path, num_games=1, plies_per_game=10)

            # Create cache dir
            cache_dir = pathlib.Path(tmpdir) / "move_cache"
            cache_dir.mkdir()

            os.environ["MOVE_CACHE_DIR"] = str(cache_dir)

            # Create dataset with specific window_len and stride
            ds = StreamingMultiChunkDataset([chunk_path], window_len=8, stride=2, cache_size=1)

            # Access a window to trigger cache creation
            _ = ds[0]
            ds.close()

            # Check cache filename
            cache_files = list(cache_dir.glob("*.moves.npy"))
            assert len(cache_files) == 1
            filename = cache_files[0].name
            assert "w8_s2" in filename, f"Cache filename {filename} should include window_len and stride"


class TestCacheFilenameCollision:
    """Test that cache filenames include path hash to avoid collisions."""

    def test_different_chunks_different_cache_files(self):
        """Two chunks with same stem but different paths should have different cache files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create two chunks with same stem in different subdirs
            chunk1_dir = pathlib.Path(tmpdir) / "chunk_a"
            chunk1_dir.mkdir()
            chunk1_path = chunk1_dir / "train_positions.npz"
            _make_synthetic_npz(chunk1_path, num_games=1, plies_per_game=10)

            chunk2_dir = pathlib.Path(tmpdir) / "chunk_b"
            chunk2_dir.mkdir()
            chunk2_path = chunk2_dir / "train_positions.npz"
            _make_synthetic_npz(chunk2_path, num_games=1, plies_per_game=10)

            cache_dir = pathlib.Path(tmpdir) / "move_cache"
            cache_dir.mkdir()
            os.environ["MOVE_CACHE_DIR"] = str(cache_dir)

            # Access both chunks
            ds1 = StreamingMultiChunkDataset([chunk1_path], window_len=4, stride=1, cache_size=1)
            _ = ds1[0]
            ds1.close()

            ds2 = StreamingMultiChunkDataset([chunk2_path], window_len=4, stride=1, cache_size=1)
            _ = ds2[0]
            ds2.close()

            # Should have two different cache files
            cache_files = list(cache_dir.glob("*.moves.npy"))
            assert len(cache_files) == 2, f"Expected 2 cache files, got {len(cache_files)}: {[f.name for f in cache_files]}"


class TestCacheKeyChangeDetection:
    """Test that cache key detects when chunk file is regenerated with different content."""

    def test_cache_invalidated_on_chunk_change(self, monkeypatch):
        """If a chunk file is rewritten with different FENs but same window count, cache should be recomputed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_path = pathlib.Path(tmpdir) / "test_chunk.npz"

            # Create initial chunk with first set of games
            _make_synthetic_npz(chunk_path, num_games=2, plies_per_game=12)

            cache_dir = pathlib.Path(tmpdir) / "move_cache"
            cache_dir.mkdir()
            monkeypatch.setenv("MOVE_CACHE_DIR", str(cache_dir))

            # Create dataset and access windows to populate cache
            ds = StreamingMultiChunkDataset([chunk_path], window_len=4, stride=1, cache_size=1)
            original_labels = []
            for i in range(len(ds)):
                _, _, _, _, move_label = ds[i]
                original_labels.append(move_label)
            ds.close()

            # Verify cache file exists
            cache_files = list(cache_dir.glob("*.moves.npy"))
            assert len(cache_files) == 1
            original_cache_stat = cache_files[0].stat()
            original_cache_mtime = original_cache_stat.st_mtime_ns

            # Rewrite chunk with DIFFERENT FENs but same window count
            import time
            time.sleep(0.01)  # Ensure mtime changes
            _make_synthetic_npz(chunk_path, num_games=2, plies_per_game=12)  # Different random games

            # Create new dataset with same parameters - should recompute because mtime changed
            ds2 = StreamingMultiChunkDataset([chunk_path], window_len=4, stride=1, cache_size=1)
            new_labels = []
            for i in range(len(ds2)):
                _, _, _, _, move_label = ds2[i]
                new_labels.append(move_label)
            ds2.close()

            # Labels should be different (new cache computed)
            assert new_labels != original_labels, "Cache should have been invalidated when chunk file changed"

            # New cache file should have been created (different mtime in filename)
            cache_files = list(cache_dir.glob("*.moves.npy"))
            # Should have either 1 file (overwritten) or 2 files (old + new)
            # But the labels accessed should be from the new cache
            assert len(cache_files) >= 1


class TestAtomicWrites:
    """Test that cache writes are atomic (no partial files left behind)."""

    def test_atomic_write_no_temp_files_left(self, monkeypatch):
        """Two sequential saves of different arrays leave one valid file equal to the last array, no temp files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_path = pathlib.Path(tmpdir) / "test_chunk.npz"
            _make_synthetic_npz(chunk_path, num_games=2, plies_per_game=12)

            cache_dir = pathlib.Path(tmpdir) / "move_cache"
            cache_dir.mkdir()
            monkeypatch.setenv("MOVE_CACHE_DIR", str(cache_dir))

            from src.models.sequence_dataset import _save_move_labels, _load_or_init_move_labels

            # Create initial labels array
            labels1 = np.array([1, 2, 3, 4, 5], dtype=np.int32)
            labels2 = np.array([10, 20, 30, 40, 50], dtype=np.int32)

            # Save first array
            _save_move_labels(labels1, chunk_path, 4, 1)

            # Save second array (simulating another worker saving)
            _save_move_labels(labels2, chunk_path, 4, 1)

            # Check final file equals labels2
            cache_files = list(cache_dir.glob("*.moves.npy"))
            assert len(cache_files) == 1, f"Expected 1 cache file, got {len(cache_files)}"
            final_labels = np.load(cache_files[0])
            assert np.array_equal(final_labels, labels2), "Final cache should equal last saved array"

            # Check no temp files left
            temp_files = list(cache_dir.glob("*.tmp.*"))
            assert len(temp_files) == 0, f"Temp files left behind: {[f.name for f in temp_files]}"

    def test_atomic_write_failure_cleans_temp(self, monkeypatch):
        """If np.save fails, temp file is cleaned up."""
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_path = pathlib.Path(tmpdir) / "test_chunk.npz"
            _make_synthetic_npz(chunk_path, num_games=2, plies_per_game=12)

            cache_dir = pathlib.Path(tmpdir) / "move_cache"
            cache_dir.mkdir()
            monkeypatch.setenv("MOVE_CACHE_DIR", str(cache_dir))

            from src.models.sequence_dataset import _save_move_labels

            # Make np.save fail
            import src.models.sequence_dataset as seq_ds
            original_save = np.save

            def failing_save(*args, **kwargs):
                raise OSError("Simulated disk full")

            monkeypatch.setattr(np, "save", failing_save)

            labels = np.array([1, 2, 3], dtype=np.int32)
            result = _save_move_labels(labels, chunk_path, 4, 1)

            # Restore np.save
            monkeypatch.setattr(seq_ds.np, "save", original_save)

            # Should return False
            assert result is False

            # No temp files should remain
            temp_files = list(cache_dir.glob("*.tmp.*"))
            assert len(temp_files) == 0, f"Temp files left behind after failure: {[f.name for f in temp_files]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])