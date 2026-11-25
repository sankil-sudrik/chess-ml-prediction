import numpy as np
import pathlib
from typing import List, Tuple, Dict, Union
import torch
from torch.utils.data import Dataset

class SequenceDataset(Dataset):
    """Dataset that yields fixed‑length chronological windows of board tensors.

    Parameters
    ----------
    npz_path: str | pathlib.Path
        Path to a ``*_positions.npz`` file produced by ``build_dataset.py``.
    window_len: int, default 8
        Length of the temporal window. Windows shorter than this are discarded.
    stride: int, default 1
        Step size between consecutive windows within the same game.
    """

    def __init__(self, npz_path: str | pathlib.Path, window_len: int = 8, stride: int = 1):
        path = pathlib.Path(npz_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        # Required fields
        required = {"tensors", "outcomes", "game_ids", "plies", "white_elos", "black_elos"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(f"Missing fields in NPZ: {missing}")
        # Convert to convenient Python structures
        self.tensors = data["tensors"]          # (N, 8, 8, 18) uint8
        self.outcomes = data["outcomes"]        # (N,) int8
        self.game_ids = data["game_ids"]        # (N,) object -> bytes/str
        self.plies = data["plies"]              # (N,) int32
        self.white_elos = data["white_elos"]    # (N,) int32
        self.black_elos = data["black_elos"]    # (N,) int32

        # Ensure ordering by (game_id, ply)
        order = np.lexsort((self.plies, self.game_ids))
        self.tensors = self.tensors[order]
        self.outcomes = self.outcomes[order]
        self.game_ids = self.game_ids[order]
        self.plies = self.plies[order]
        self.white_elos = self.white_elos[order]
        self.black_elos = self.black_elos[order]

        self.window_len = int(window_len)
        self.stride = int(stride)

        # Build index mapping: list of (start_idx, game_id)
        self._windows: List[Tuple[int, bytes]] = []
        # Group positions by game_id
        unique_ids, start_idxs, counts = np.unique(self.game_ids, return_index=True, return_counts=True)
        for gid, start, cnt in zip(unique_ids, start_idxs, counts):
            # slice for this game
            game_slice = slice(start, start + cnt)
            n_positions = cnt
            if n_positions < self.window_len:
                # Not enough positions – skip entirely (early‑position handling)
                continue
            # Generate windows within the game
            for w_start in range(0, n_positions - self.window_len + 1, self.stride):
                self._windows.append((start + w_start, gid))

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a single training example.

        Returns
        -------
        positions : torch.Tensor (window_len, 8, 8, 18) uint8
        white_elo : torch.Tensor scalar (float)
        black_elo : torch.Tensor scalar (float)
        label     : torch.Tensor scalar (int64) – game outcome (0,1,2)
        """
        start_idx, _gid = self._windows[idx]
        # Slice the window – shape (window_len, 8, 8, 18)
        pos_np = self.tensors[start_idx : start_idx + self.window_len]
        # All auxiliary fields are constant within a game; we take the first element
        white = float(self.white_elos[start_idx])
        black = float(self.black_elos[start_idx])
        label = int(self.outcomes[start_idx])
        # Convert to torch tensors (keep uint8 for positions)
        positions = torch.from_numpy(pos_np)          # dtype uint8
        white_elo = torch.tensor(white, dtype=torch.float32)
        black_elo = torch.tensor(black, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)
        return positions, white_elo, black_elo, label


class MultiChunkDataset(Dataset):
    """RAM-safe streaming dataset over many chunk NPZ files.

    Opens one chunk at a time, reads the requested window, and closes the
    file. Only small metadata arrays (game_ids, plies) are held in memory
    during index construction; the large ``tensors`` array is never held in
    RAM for more than a single window.

    Parameters
    ----------
    chunk_paths : List[str | pathlib.Path]
        Paths to ``*_positions.npz`` chunk files.
    window_len : int, default 8
        Length of the temporal window.
    stride : int, default 1
        Step size between consecutive windows within the same game.
    """

    def __init__(
        self,
        chunk_paths: List[Union[str, pathlib.Path]],
        window_len: int = 8,
        stride: int = 1,
    ):
        self.chunk_paths = [pathlib.Path(p) for p in chunk_paths]
        self.window_len = int(window_len)
        self.stride = int(stride)

        # Compact window index: two flat int64 arrays instead of millions of tuples.
        # _window_chunk[i]  = chunk index for window i
        # _window_start[i]  = start position index within that chunk (sorted order)
        chunk_indices: List[np.ndarray] = []
        start_indices: List[np.ndarray] = []

        for ci, path in enumerate(self.chunk_paths):
            if not path.is_file():
                raise FileNotFoundError(f"Chunk not found: {path}")
            with np.load(path, allow_pickle=False) as data:
                required = {"tensors", "outcomes", "game_ids", "plies", "white_elos", "black_elos"}
                missing = required - set(data.files)
                if missing:
                    raise KeyError(f"Missing fields in {path}: {missing}")

                game_ids = data["game_ids"]
                plies = data["plies"]
                n = len(game_ids)

                # Sort order by (game_id, ply) — same as SequenceDataset
                order = np.lexsort((plies, game_ids))
                sorted_gids = game_ids[order]

                # Group contiguous runs of the same game_id in sorted order
                # np.unique with return_index/return_counts on sorted array gives
                # start offsets and counts per game — O(N) in C, no Python dict.
                _unique_ids, game_starts, game_counts = np.unique(
                    sorted_gids, return_index=True, return_counts=True
                )

                # For each game with enough positions, generate window starts
                valid_mask = game_counts >= self.window_len
                valid_starts = game_starts[valid_mask]
                valid_counts = game_counts[valid_mask]

                # Number of windows per valid game: (count - window_len) // stride + 1
                n_windows_per_game = (valid_counts - self.window_len) // self.stride + 1
                total_windows = int(n_windows_per_game.sum())

                if total_windows == 0:
                    continue

                # Build flat array of window start positions in sorted-order indexing
                # Repeat each game's start offset by the number of windows it contributes
                game_start_repeated = np.repeat(valid_starts, n_windows_per_game)
                # Offsets within each game: 0, stride, 2*stride, ... for each game
                offsets = np.concatenate([
                    np.arange(0, (cnt - self.window_len) + 1, self.stride)
                    for cnt in valid_counts
                ])
                starts_sorted = game_start_repeated + offsets

                # Map sorted-order index back to original array index via order[]
                starts_original = order[starts_sorted]

                chunk_indices.append(np.full(len(starts_original), ci, dtype=np.int32))
                start_indices.append(starts_original.astype(np.int32))

        if chunk_indices:
            self._window_chunk = np.concatenate(chunk_indices)
            self._window_start = np.concatenate(start_indices)
        else:
            self._window_chunk = np.empty(0, dtype=np.int32)
            self._window_start = np.empty(0, dtype=np.int32)

        # Cache: at most one chunk open at a time
        self._cached_chunk_idx: int = -1
        self._cached_data = None

    def __len__(self) -> int:
        return len(self._window_start)

    def _open_chunk(self, chunk_idx: int):
        """Open a chunk and cache it. Closes the previous chunk if switching."""
        if self._cached_chunk_idx == chunk_idx and self._cached_data is not None:
            return self._cached_data
        # Close previous chunk
        if self._cached_data is not None:
            self._cached_data["handle"].close()
            self._cached_data = None
            self._cached_chunk_idx = -1
        # Open new chunk
        data = np.load(self.chunk_paths[chunk_idx], allow_pickle=False)
        # Compute sort order once per chunk open
        order = np.lexsort((data["plies"], data["game_ids"]))
        self._cached_data = {
            "tensors": data["tensors"],
            "outcomes": data["outcomes"],
            "white_elos": data["white_elos"],
            "black_elos": data["black_elos"],
            "order": order,
            "handle": data,
        }
        self._cached_chunk_idx = chunk_idx
        return self._cached_data

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a single training example from the appropriate chunk."""
        chunk_idx = int(self._window_chunk[idx])
        start_idx = int(self._window_start[idx])

        chunk = self._open_chunk(chunk_idx)
        order = chunk["order"]

        # Map original index to sorted index for correct alignment
        sorted_idx = order[start_idx]
        end_sorted_idx = order[start_idx + self.window_len - 1]

        # Read window positions (sorted order) from chunk
        # Since order maps sorted->original, we need original indices for the window
        # The window in original array order is start_idx..start_idx+window_len
        # But we want sorted order. Since windows were built from sorted indices,
        # start_idx is already in sorted-order space. We need to map back to original.
        # Actually: _window_start stores ORIGINAL array indices (mapped via order[starts_sorted]).
        # So we read directly from the unsorted arrays at start_idx.
        pos_np = chunk["tensors"][start_idx : start_idx + self.window_len]
        white = float(chunk["white_elos"][start_idx])
        black = float(chunk["black_elos"][start_idx])
        label = int(chunk["outcomes"][start_idx])

        positions = torch.from_numpy(np.array(pos_np))  # copy to tensor
        white_elo = torch.tensor(white, dtype=torch.float32)
        black_elo = torch.tensor(black, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)
        return positions, white_elo, black_elo, label

    def __del__(self):
        if self._cached_data is not None:
            try:
                self._cached_data["handle"].close()
            except Exception:
                pass

