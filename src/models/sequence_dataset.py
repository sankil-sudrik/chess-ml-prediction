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
    """Streams fixed-length windows across multiple chunk NPZ files via mmap.

    Parameters
    ----------
    chunk_paths : List[str | pathlib.Path]
        List of paths to ``*_positions.npz`` chunk files.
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

        # Build global index: list of (chunk_idx, start_idx, game_id, chunk_game_start)
        self._windows: List[Tuple[int, int, bytes, int]] = []
        self._chunk_data: List[Dict] = []

        for ci, path in enumerate(self.chunk_paths):
            if not path.is_file():
                raise FileNotFoundError(f"Chunk not found: {path}")
            data = np.load(path, mmap_mode='r', allow_pickle=False)
            required = {"tensors", "outcomes", "game_ids", "plies", "white_elos", "black_elos"}
            missing = required - set(data.files)
            if missing:
                raise KeyError(f"Missing fields in {path}: {missing}")

            # Store references (mmap arrays, not copies)
            self._chunk_data.append({
                "tensors": data["tensors"],
                "outcomes": data["outcomes"],
                "game_ids": data["game_ids"],
                "plies": data["plies"],
                "white_elos": data["white_elos"],
                "black_elos": data["black_elos"],
            })

            # Build windows for this chunk (same logic as SequenceDataset)
            game_ids = data["game_ids"]
            plies = data["plies"]
            order = np.lexsort((plies, game_ids))
            tensors = data["tensors"][order]
            outcomes = data["outcomes"][order]
            game_ids = game_ids[order]
            plies = plies[order]
            white_elos = data["white_elos"][order]
            black_elos = data["black_elos"][order]

            unique_ids, start_idxs, counts = np.unique(game_ids, return_index=True, return_counts=True)
            for gid, start, cnt in zip(unique_ids, start_idxs, counts):
                if cnt < self.window_len:
                    continue
                for w_start in range(0, cnt - self.window_len + 1, self.stride):
                    self._windows.append((ci, start + w_start, gid, start))

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a single training example from the appropriate chunk."""
        chunk_idx, start_idx, _gid, chunk_game_start = self._windows[idx]
        chunk = self._chunk_data[chunk_idx]

        # Slice the window – shape (window_len, 8, 8, 18)
        pos_np = chunk["tensors"][start_idx : start_idx + self.window_len]
        # Auxiliary fields constant within a game; take first element of window
        white = float(chunk["white_elos"][start_idx])
        black = float(chunk["black_elos"][start_idx])
        label = int(chunk["outcomes"][start_idx])

        positions = torch.from_numpy(np.array(pos_np))  # copy mmap slice to tensor
        white_elo = torch.tensor(white, dtype=torch.float32)
        black_elo = torch.tensor(black, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)
        return positions, white_elo, black_elo, label

