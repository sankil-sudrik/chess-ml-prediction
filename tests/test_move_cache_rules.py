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
                                  window_starts, chunk_path, stride, pending_count=None):
                nonlocal call_count
                if move_labels[local_window_idx] == sequence_dataset.MOVE_LABEL_UNCOMPUTED:
                    call_count += 1
                return original_get_lazy(move_labels, local_window_idx, chunk_data, window_len,
                                         window_starts, chunk_path, stride, pending_count)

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
    """Test that read-only cache folder doesn't crash training and logs one warning."""

    def test_read_only_cache_folder_logs_warning_and_continues(self, caplog, monkeypatch):
        """If cache folder cannot be written, training-style reads still return correct labels and log exactly one warning."""
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_path = pathlib.Path(tmpdir) / "test_chunk.npz"
            _make_synthetic_npz(chunk_path, num_games=2, plies_per_game=10)

            # Create a read-only cache directory
            cache_dir = pathlib.Path(tmpdir) / "move_cache"
            cache_dir.mkdir()
            # Make it read-only (on Windows, this is different)
            if sys.platform != "win32":
                os.chmod(cache_dir, stat.S_IRUSR | stat.S_IXUSR)  # read and execute only

            monkeypatch.setenv("MOVE_CACHE_DIR", str(cache_dir))

            # Set up logging capture
            caplog.set_level(logging.WARNING, logger="src.models.sequence_dataset")

            # Create dataset and access windows
            ds = StreamingMultiChunkDataset([chunk_path], window_len=4, stride=1, cache_size=1)

            # Get first window (will compute and try to cache)
            positions, white_elo, black_elo, label, move_label = ds[0]

            # Verify we got valid data
            assert positions is not None
            assert isinstance(move_label, int)

            # Close dataset
            ds.close()

            # Check that exactly one warning was logged about cache write failure
            warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
            cache_warnings = [msg for msg in warning_messages if "cache" in msg.lower() and ("write" in msg.lower() or "save" in msg.lower() or "writable" in msg.lower())]

            # On Windows, read-only directories may still allow writes, so this test documents expected behavior
            # On Unix, we expect exactly one warning
            if sys.platform != "win32":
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])