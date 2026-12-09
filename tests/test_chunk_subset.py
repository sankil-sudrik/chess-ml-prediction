"""Chunk-subset sampling: each epoch reads only a few train chunks; val uses a fixed chunk set."""
import pathlib
import tempfile

import numpy as np

from src.models.sequence_dataset import StreamingMultiChunkDataset, StreamingSampler
from src.models.train_sequence import create_dataloaders

N_CHUNKS = 8
GAMES_PER_CHUNK = 4
PLIES = 50


def _write_chunks(root: pathlib.Path, prefix: str):
    paths = []
    for c in range(N_CHUNKS):
        rows = GAMES_PER_CHUNK * PLIES
        game_ids = np.array([f"{prefix}{c}g{g:02d}" for g in range(GAMES_PER_CHUNK) for _ in range(PLIES)])
        plies = np.array([p for _ in range(GAMES_PER_CHUNK) for p in range(PLIES)], dtype=np.int16)
        path = root / f"{prefix}_chunk{c}_train_positions.npz"
        np.savez(
            path,
            tensors=np.zeros((rows, 8, 8, 18), dtype=np.uint8),
            outcomes=np.zeros(rows, dtype=np.int8),
            white_elos=np.full(rows, 1500, dtype=np.int16),
            black_elos=np.full(rows, 1500, dtype=np.int16),
            plies=plies,
            game_ids=game_ids,
            fens=np.array([f"fen{i}" for i in range(rows)]),
        )
        paths.append(path)
    return paths


def _chunk_of(dataset, global_idx):
    offs = np.cumsum([0] + list(dataset._chunk_window_counts))
    return int(np.searchsorted(offs, global_idx, side="right") - 1)


def test_epoch_reads_only_chunks_per_epoch_and_right_count():
    with tempfile.TemporaryDirectory() as d:
        paths = _write_chunks(pathlib.Path(d), "tr")
        ds = StreamingMultiChunkDataset(paths, window_len=8, stride=1, cache_size=1)
        sampler = StreamingSampler(ds, epoch=0, seed=42, sample_frac=0.25, chunks_per_epoch=3)
        idx = list(sampler)
        used = {_chunk_of(ds, i) for i in idx}
        assert len(used) <= 3, f"epoch touched {len(used)} chunks, expected <= 3"
        assert len(idx) == len(sampler) == int(round(len(ds) * 0.25))


def test_chunk_choice_changes_between_epochs_and_is_reproducible():
    with tempfile.TemporaryDirectory() as d:
        paths = _write_chunks(pathlib.Path(d), "tr")
        ds = StreamingMultiChunkDataset(paths, window_len=8, stride=1, cache_size=1)
        sets = []
        for ep in range(6):
            s = StreamingSampler(ds, epoch=ep, seed=42, sample_frac=0.25, chunks_per_epoch=3)
            sets.append(frozenset(_chunk_of(ds, i) for i in s))
        assert len(set(sets)) >= 2, "chunk choice never changed across epochs"
        again = StreamingSampler(ds, epoch=2, seed=42, sample_frac=0.25, chunks_per_epoch=3)
        first = StreamingSampler(ds, epoch=2, seed=42, sample_frac=0.25, chunks_per_epoch=3)
        assert list(again) == list(first), "same seed and epoch must give the same order"


def test_val_chunk_subset_is_fixed_across_epochs():
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d)
        train = _write_chunks(root, "tr")
        val = _write_chunks(root, "va")
        _, vl0 = create_dataloaders(
            train, val, batch_size=4, window_len=8, stride=1, cache_size=1, num_workers=0,
            epoch=0, seed=42, train_sample_frac=0.25, val_max_windows=50,
            train_chunks_per_epoch=3, val_num_chunks=2,
        )
        _, vl5 = create_dataloaders(
            train, val, batch_size=4, window_len=8, stride=1, cache_size=1, num_workers=0,
            epoch=5, seed=42, train_sample_frac=0.25, val_max_windows=50,
            train_chunks_per_epoch=3, val_num_chunks=2,
        )
        assert len(vl0.dataset.chunk_paths) == 2
        assert vl0.dataset.chunk_paths == vl5.dataset.chunk_paths


def test_metadata_scanned_once_across_rebuilds():
    from unittest import mock
    from src.models import sequence_dataset as sd
    with tempfile.TemporaryDirectory() as d:
        paths = _write_chunks(pathlib.Path(d), "memo")
        sd._CHUNK_METADATA_MEMO.clear()
        with mock.patch.object(sd._ChunkMetadata, "_load_metadata", autospec=True,
                               side_effect=sd._ChunkMetadata._load_metadata) as load:
            sd.StreamingMultiChunkDataset(paths, window_len=8, stride=1, cache_size=1)
            first = load.call_count
            sd.StreamingMultiChunkDataset(paths, window_len=8, stride=1, cache_size=1)
            sd.StreamingMultiChunkDataset(paths, window_len=8, stride=1, cache_size=1)
            assert first == len(paths), f"first build scanned {first} times"
            assert load.call_count == first, "rebuilding datasets rescanned chunks"
