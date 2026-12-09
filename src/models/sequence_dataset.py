import math
import numpy as np
import pathlib
from typing import List, Tuple, Dict, Union, Optional, Iterator
import torch
from torch.utils.data import Dataset, Sampler
import threading
import os
import chess
import logging
from src.data.board_encoder import encode_move

# Sentinel value for "not yet computed" move labels
MOVE_LABEL_UNCOMPUTED = -2

logger = logging.getLogger(__name__)


def _get_move_cache_dir() -> pathlib.Path:
    """Get the cache directory for move labels.

    Priority:
    1. MOVE_CACHE_DIR environment variable
    2. /kaggle/working/move_cache (if exists, for Kaggle)
    3. .move_cache/ in the repo (local development)
    """
    env_dir = os.environ.get("MOVE_CACHE_DIR")
    if env_dir:
        return pathlib.Path(env_dir)

    kaggle_dir = pathlib.Path("/kaggle/working/move_cache")
    if kaggle_dir.exists():
        return kaggle_dir

    # Local development: use .move_cache in repo
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    return repo_root / ".move_cache"


def _make_cache_filename(chunk_path: pathlib.Path, window_len: int, stride: int, stat_info: Optional[os.stat_result] = None) -> str:
    """Create a cache filename that includes the path hash, file size, mtime, window_len and stride to avoid collisions."""
    import hashlib
    path_key = hashlib.md5(str(chunk_path.resolve()).encode()).hexdigest()[:8]
    if stat_info is not None:
        file_info = f"{stat_info.st_size}_{stat_info.st_mtime_ns}"
    else:
        # Fallback for backward compatibility
        stat_info = chunk_path.stat()
        file_info = f"{stat_info.st_size}_{stat_info.st_mtime_ns}"
    return f"{chunk_path.stem}_{path_key}_{file_info}_w{window_len}_s{stride}.moves.npy"


def _ensure_cache_dir(cache_dir: pathlib.Path) -> bool:
    """Ensure cache directory exists. Returns True if successful."""
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        return True
    except Exception as e:
        logger.warning(f"Could not create move cache directory {cache_dir}: {e}")
        return False


def _load_or_init_move_labels(
    chunk_path: pathlib.Path,
    window_len: int,
    stride: int,
    chunk_data: Optional[Dict] = None,
    metadata: Optional["_ChunkMetadata"] = None,
) -> np.ndarray:
    """Load move labels from cache or initialize lazy array (filled with -2 sentinel).

    Returns an int32 array of shape [num_windows] with values:
    - >= 0: computed move label
    - -1: no move available (derivation failed or no FEN)
    - -2: not yet computed (lazy sentinel)
    """
    cache_dir = _get_move_cache_dir()
    stat_info = chunk_path.stat()
    cache_filename = _make_cache_filename(chunk_path, window_len, stride, stat_info)
    cache_path = cache_dir / cache_filename

    # Try to load existing cache
    if cache_path.exists():
        try:
            cached = np.load(cache_path, mmap_mode='r')
            # Verify length matches expected windows
            if metadata is None:
                metadata = _ChunkMetadata(chunk_path, window_len, stride)
            if len(cached) == metadata.num_windows:
                # Copy to writable array for lazy updates
                return np.array(cached, copy=True)
        except Exception:
            pass  # Fall through to reinitialize

    # Initialize lazy array with sentinel -2
    if metadata is None:
        metadata = _ChunkMetadata(chunk_path, window_len, stride)
    num_windows = metadata.num_windows
    return np.full(num_windows, MOVE_LABEL_UNCOMPUTED, dtype=np.int32)


def _save_move_labels(
    move_labels: np.ndarray,
    chunk_path: pathlib.Path,
    window_len: int,
    stride: int,
) -> bool:
    """Save move labels to cache file atomically. Returns True on success."""
    cache_dir = _get_move_cache_dir()
    if not _ensure_cache_dir(cache_dir):
        logger.warning(f"Move cache directory not writable: {cache_dir}. Keeping labels in memory only.")
        return False

    stat_info = chunk_path.stat()
    cache_filename = _make_cache_filename(chunk_path, window_len, stride, stat_info)
    cache_path = cache_dir / cache_filename

    # Write to temp file first, then atomically replace
    # np.save appends .npy if not present, so temp path must end with .npy
    import os
    temp_name = f"{cache_path.stem}.tmp.{os.getpid()}.npy"
    temp_path = cache_dir / temp_name
    try:
        np.save(temp_path, move_labels)
        os.replace(temp_path, cache_path)
        return True
    except Exception as e:
        # Clean up temp file on failure
        try:
            if temp_path.exists():
                temp_path.unlink()
        except Exception:
            pass
        logger.warning(f"Failed to save move label cache to {cache_path}: {e}. Keeping labels in memory only.")
        return False


def _compute_single_move_label(
    chunk_data: Dict,
    start_idx: int,
    window_len: int,
) -> int:
    """Compute move label for a single window using fast derivation."""
    from src.models.fast_move_derivation import derive_move_from_chunk_fast
    return derive_move_from_chunk_fast(chunk_data, start_idx, window_len)


def _load_or_compute_move_labels(
    chunk_path: pathlib.Path,
    window_len: int,
    stride: int,
    chunk_data: Optional[Dict] = None,
    metadata: Optional["_ChunkMetadata"] = None,
) -> np.ndarray:
    """Load move labels from cache or initialize lazy array.

    This replaces the old eager precompute. The returned array is the
    lazy array (may contain -2 sentinels). Individual labels are computed
    on demand via _get_move_label_lazy.
    """
    return _load_or_init_move_labels(chunk_path, window_len, stride, chunk_data, metadata)


# Batch disk writes: saving the whole cache after every single label would be
# O(n^2) I/O on large chunks. Save based on time interval or larger batch size.
_SAVE_BATCH_SIZE = 512
_SAVE_TIME_INTERVAL = 60.0  # seconds
_SAVE_WINDOW_FRACTION = 0.05  # 1/20 of chunk's windows


def _get_move_label_lazy(
    move_labels: np.ndarray,
    local_window_idx: int,
    chunk_data: Dict,
    window_len: int,
    window_starts: np.ndarray,
    chunk_path: pathlib.Path,
    stride: int,
    pending_count: Optional[Dict[str, int]] = None,
    last_save_time: Optional[Dict[str, float]] = None,
) -> int:
    """Get move label, computing it lazily if needed.

    If the slot contains MOVE_LABEL_UNCOMPUTED (-2), computes the label and
    stores it. The cache is saved when either:
    - _SAVE_TIME_INTERVAL seconds have passed since last save, OR
    - _SAVE_WINDOW_FRACTION of the chunk's windows have been newly computed
    Callers should call _flush_move_label_cache on close() to write the tail.
    """
    import time
    label = move_labels[local_window_idx]
    if label != MOVE_LABEL_UNCOMPUTED:
        return int(label)

    # Compute on demand
    start_idx = int(window_starts[local_window_idx])
    label = _compute_single_move_label(chunk_data, start_idx, window_len)
    move_labels[local_window_idx] = label

    if pending_count is None:
        pending_count = {}
    if last_save_time is None:
        last_save_time = {}
    key = str(chunk_path)
    pending_count[key] = pending_count.get(key, 0) + 1

    # Determine save threshold based on chunk size
    chunk_num_windows = len(move_labels)
    save_threshold = max(_SAVE_BATCH_SIZE, int(chunk_num_windows * _SAVE_WINDOW_FRACTION))

    now = time.time()
    # Initialize last_save_time to now on first access to avoid immediate save
    if key not in last_save_time:
        last_save_time[key] = now
    last_time = last_save_time[key]
    time_elapsed = now - last_time

    if pending_count[key] >= save_threshold or time_elapsed >= _SAVE_TIME_INTERVAL:
        pending_count[key] = 0
        last_save_time[key] = now
        _save_move_labels(move_labels, chunk_path, window_len, stride)

    return int(label)


def _flush_move_label_cache(
    move_labels_cache: Dict[int, np.ndarray],
    chunk_paths: List[pathlib.Path],
    window_len: int,
    stride: int,
) -> None:
    """Write any pending (unsaved) move labels for a dataset's chunks."""
    for chunk_idx, move_labels in move_labels_cache.items():
        has_uncomputed = MOVE_LABEL_UNCOMPUTED in np.unique(move_labels)
        has_computed = np.any(move_labels != MOVE_LABEL_UNCOMPUTED)
        if has_computed:
            # Save if we made any progress (fresh init array is all -2)
            # This covers both partially computed and fully computed cases
            _save_move_labels(move_labels, chunk_paths[chunk_idx], window_len, stride)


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

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return a single training example.

        Returns
        -------
        positions : torch.Tensor (window_len, 8, 8, 18) uint8
        white_elo : torch.Tensor scalar (float)
        black_elo : torch.Tensor scalar (float)
        label     : torch.Tensor scalar (int64) – game outcome (0,1,2)
        move_label: int - always -1 (no FEN data available in this dataset)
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
        black_elo = torch.tensor(black, dtype=torch.long)
        label = torch.tensor(label, dtype=torch.long)
        move_label = -1  # No FEN data available
        return positions, white_elo, black_elo, label, move_label


class _ChunkMetadata:
    """Lightweight metadata for a single chunk file - loads only window_starts array."""
    def __init__(self, path: pathlib.Path, window_len: int, stride: int):
        self.path = path
        self.window_len = window_len
        self.stride = stride
        self._window_starts: Optional[np.ndarray] = None  # start indices in original array
        self._num_windows: int = -1
        self._loaded = False

    def _load_metadata(self):
        """Load only metadata arrays (game_ids, plies) and compute window index.

        Does NOT store game_ids, plies, or order arrays - only computes and stores
        the flat window_starts array (int32) which is ~4 bytes per window.
        """
        with np.load(self.path, allow_pickle=False) as data:
            game_ids = data["game_ids"]
            plies = data["plies"]

            # Sort order by (game_id, ply) — same as SequenceDataset
            order = np.lexsort((plies, game_ids))
            sorted_gids = game_ids[order]

            # Group contiguous runs of the same game_id in sorted order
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
                self._window_starts = np.empty(0, dtype=np.int32)
                self._num_windows = 0
                self._loaded = True
                return

            # Build flat array of window start positions in sorted-order indexing
            game_start_repeated = np.repeat(valid_starts, n_windows_per_game)
            offsets = np.concatenate([
                np.arange(0, (cnt - self.window_len) + 1, self.stride)
                for cnt in valid_counts
            ])
            starts_sorted = game_start_repeated + offsets

            # Map sorted-order index back to original array index via order[]
            starts_original = order[starts_sorted]

            self._window_starts = starts_original.astype(np.int32)
            self._num_windows = total_windows
            self._loaded = True

    @property
    def num_windows(self) -> int:
        if not self._loaded:
            self._load_metadata()
        return self._num_windows

    @property
    def window_starts(self) -> np.ndarray:
        if not self._loaded:
            self._load_metadata()
        return self._window_starts


# Process-wide memo: scanning a chunk's metadata decompresses game_ids and plies,
# which is slow. Datasets are rebuilt every epoch, so reuse one scan per chunk.
_CHUNK_METADATA_MEMO: Dict[tuple, "_ChunkMetadata"] = {}


def _get_chunk_metadata(path: pathlib.Path, window_len: int, stride: int) -> "_ChunkMetadata":
    path = pathlib.Path(path)
    key = (str(path), path.stat().st_mtime_ns, int(window_len), int(stride))
    meta = _CHUNK_METADATA_MEMO.get(key)
    if meta is None:
        meta = _ChunkMetadata(path, window_len, stride)
        _CHUNK_METADATA_MEMO[key] = meta
    return meta


class _ChunkCache:
    """Thread-safe LRU cache for chunk data with bounded size.

    IMPORTANT: NPZ files do NOT support memory-mapping of internal arrays.
    Accessing any array (e.g., data["tensors"]) fully decompresses that array into RAM.
    This cache bounds the number of simultaneously decompressed chunks.
    """
    def __init__(self, max_chunks: int = 1):
        self.max_chunks = max_chunks
        self._cache: Dict[int, Dict] = {}
        self._order: List[int] = []  # LRU order
        self._lock = threading.Lock()

    def get(self, chunk_idx: int, path: pathlib.Path, window_len: int, stride: int) -> Dict:
        with self._lock:
            if chunk_idx in self._cache:
                # Move to front (most recently used)
                self._order.remove(chunk_idx)
                self._order.insert(0, chunk_idx)
                return self._cache[chunk_idx]

            # Need to load new chunk
            if len(self._cache) >= self.max_chunks:
                # Evict least recently used - explicitly free arrays
                evict_idx = self._order.pop()
                evicted = self._cache.pop(evict_idx)
                try:
                    # Explicitly delete large arrays before closing handle
                    for key in ("tensors", "outcomes", "white_elos", "black_elos", "order", "fens"):
                        if key in evicted:
                            del evicted[key]
                    evicted["handle"].close()
                except Exception:
                    pass
                # Force garbage collection to reclaim memory
                import gc
                gc.collect()

            # Load new chunk - this FULLY DECOMPRESSES arrays into RAM
            # Note: FEN strings require allow_pickle=True
            data = np.load(path, allow_pickle=True)
            order = np.lexsort((data["plies"], data["game_ids"]))
            chunk_data = {
                "tensors": data["tensors"],
                "outcomes": data["outcomes"],
                "white_elos": data["white_elos"],
                "black_elos": data["black_elos"],
                "order": order,
                "handle": data,
            }
            # FEN strings for each position — enables move label derivation (optional)
            if "fens" in data:
                chunk_data["fens"] = data["fens"]
            self._cache[chunk_idx] = chunk_data
            self._order.insert(0, chunk_idx)
            return chunk_data

    def clear(self):
        with self._lock:
            for chunk_data in self._cache.values():
                try:
                    for key in ("tensors", "outcomes", "white_elos", "black_elos", "order", "fens"):
                        if key in chunk_data:
                            del chunk_data[key]
                    chunk_data["handle"].close()
                except Exception:
                    pass
            self._cache.clear()
            self._order.clear()
            import gc
            gc.collect()

    def __del__(self):
        # During interpreter shutdown, modules may be None; avoid ImportError
        try:
            self.clear()
        except Exception:
            pass


def _derive_move_label_from_chunk(chunk_data: Dict, window_start_idx: int, window_len: int = 1) -> int:
    """Derive the move action_id from the position after a window (fast version).

    The move is derived from the last position in the window (window_start_idx + window_len - 1)
    to the next position after the window (window_start_idx + window_len).

    This gives the move that follows the input sequence, which is what the model should predict.
    Returns action_id (0..4191) or -1 if the diff is not exactly one legal move or FENs unavailable.
    """
    from src.models.fast_move_derivation import derive_move_from_chunk_fast
    return derive_move_from_chunk_fast(chunk_data, window_start_idx, window_len)


class StreamingMultiChunkDataset(Dataset):
    """Memory-bounded streaming dataset over many chunk NPZ files with chunk interleaving.

    Key design principles:
    - Filesystem operations only to discover chunk files
    - Load chunks lazily with bounded LRU cache (default 2 chunks)
    - Release unused chunks safely via handle.close()
    - No giant global index: uses two-level index (chunk metadata + per-chunk windows)
    - Generate batches without materializing all overlapping windows
    - Interleave mini-batches from multiple training chunks to prevent chunk-specific bias
    - Weight chunk sampling by valid sample count
    - Use mini-batches and transfer only current batch to GPU
    - Start with num_workers=0 (single-threaded) for safety

    Parameters
    ----------
    chunk_paths : List[str | pathlib.Path]
        Paths to ``*_positions.npz`` chunk files.
    window_len : int, default 8
        Length of the temporal window.
    stride : int, default 1
        Step size between consecutive windows within the same game.
    cache_size : int, default 2
        Maximum number of chunks to keep open simultaneously.
    """

    def __init__(
        self,
        chunk_paths: List[Union[str, pathlib.Path]],
        window_len: int = 8,
        stride: int = 1,
        cache_size: int = 2,
    ):
        self.chunk_paths = [pathlib.Path(p) for p in chunk_paths]
        self.window_len = int(window_len)
        self.stride = int(stride)
        self.cache_size = cache_size

        # Build chunk metadata (lightweight - only loads game_ids, plies)
        self._chunk_metadata: List[_ChunkMetadata] = []
        self._chunk_window_counts: List[int] = []
        self._total_windows = 0

        for path in self.chunk_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Chunk not found: {path}")
            metadata = _get_chunk_metadata(path, self.window_len, self.stride)
            self._chunk_metadata.append(metadata)
            self._chunk_window_counts.append(metadata.num_windows)
            self._total_windows += metadata.num_windows

        if self._total_windows == 0:
            # Allow empty dataset - no valid windows
            self._chunk_weights = np.array([], dtype=np.float64)
        else:
            # Weighted chunk sampling: probability proportional to window count
            self._chunk_weights = np.array(self._chunk_window_counts, dtype=np.float64)
            self._chunk_weights = self._chunk_weights / self._chunk_weights.sum()

        # Cache for loaded chunk data
        self._cache = _ChunkCache(max_chunks=self.cache_size)

        # Lazy move labels cache (per chunk) - initialized on demand
        self._move_labels_cache: Dict[int, np.ndarray] = {}

        # Track pending unsaved move labels per chunk for batched disk writes
        self._pending_save_counts: Dict[str, int] = {}

        # Track last save time per chunk for time-based save policy
        self._last_save_times: Dict[str, float] = {}

        # Track last save time per chunk for time-based save policy
        self._last_save_times: Dict[str, float] = {}

        # For deterministic sampling within chunks
        self._chunk_rng_states: Dict[int, np.random.Generator] = {}

    def __len__(self) -> int:
        return self._total_windows

    def _get_chunk_rng(self, chunk_idx: int) -> np.random.Generator:
        """Get or create a deterministic RNG for a specific chunk."""
        if chunk_idx not in self._chunk_rng_states:
            # Seed based on chunk index for reproducibility
            self._chunk_rng_states[chunk_idx] = np.random.default_rng(seed=42 + chunk_idx * 1000)
        return self._chunk_rng_states[chunk_idx]

    def _sample_chunk(self, rng: np.random.Generator) -> int:
        """Sample a chunk index weighted by window count."""
        return int(rng.choice(len(self.chunk_paths), p=self._chunk_weights))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Note: In streaming mode with chunk interleaving, idx is used to seed
        deterministic chunk+window selection, not as a global linear index.
        The actual sampling happens via the custom sampler.
        """
        if self._total_windows == 0:
            raise IndexError("Dataset is empty - no valid windows")

        # This method supports direct indexing for compatibility
        # but the main use case is via StreamingSampler which calls _get_window_from_chunk
        # For direct indexing, we need to map global idx to chunk+local
        chunk_idx = 0
        local_idx = idx
        for ci, count in enumerate(self._chunk_window_counts):
            if local_idx < count:
                chunk_idx = ci
                break
            local_idx -= count
        else:
            chunk_idx = len(self._chunk_window_counts) - 1
            local_idx = self._chunk_window_counts[chunk_idx] - 1

        return self._get_window_from_chunk(chunk_idx, local_idx)

    def _get_window_from_chunk(
        self,
        chunk_idx: int,
        local_window_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Load a specific window from a specific chunk."""
        metadata = self._chunk_metadata[chunk_idx]
        if local_window_idx >= metadata.num_windows:
            local_window_idx = metadata.num_windows - 1

        start_idx = int(metadata.window_starts[local_window_idx])

        chunk_data = self._cache.get(
            chunk_idx,
            self.chunk_paths[chunk_idx],
            self.window_len,
            self.stride
        )

        order = chunk_data["order"]
        pos_np = chunk_data["tensors"][start_idx : start_idx + self.window_len]
        white = float(chunk_data["white_elos"][start_idx])
        black = float(chunk_data["black_elos"][start_idx])
        label = int(chunk_data["outcomes"][start_idx])

        # Get move label from lazy cache (compute on demand)
        if chunk_idx not in self._move_labels_cache:
            self._move_labels_cache[chunk_idx] = _load_or_compute_move_labels(
                self.chunk_paths[chunk_idx], self.window_len, self.stride, chunk_data,
                self._chunk_metadata[chunk_idx]
            )
        move_label = _get_move_label_lazy(
            self._move_labels_cache[chunk_idx],
            local_window_idx,
            chunk_data,
            self.window_len,
            metadata.window_starts,
            self.chunk_paths[chunk_idx],
            self.stride,
            self._pending_save_counts,
            self._last_save_times
        )

        positions = torch.from_numpy(np.array(pos_np))
        white_elo = torch.tensor(white, dtype=torch.float32)
        black_elo = torch.tensor(black, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)
        return positions, white_elo, black_elo, label, move_label

    def get_chunk_info(self) -> List[Dict]:
        """Return information about each chunk for debugging/logging."""
        return [
            {
                "path": str(self.chunk_paths[i]),
                "num_windows": self._chunk_window_counts[i],
                "weight": float(self._chunk_weights[i]),
            }
            for i in range(len(self.chunk_paths))
        ]

    def close(self):
        """Explicitly close all cached chunks and flush pending move labels."""
        _flush_move_label_cache(self._move_labels_cache, self.chunk_paths, self.window_len, self.stride)
        self._cache.clear()


class StreamingSampler(Sampler[int]):
    """Sampler that interleaves samples across chunks proportionally to their window counts.

    This prevents chunk-specific learning bias by ensuring mini-batches contain
    samples from multiple chunks rather than training on one chunk exhaustively
    before moving to the next.

    Guarantees:
    - When sample_frac == 1.0, every training window is visited exactly once per epoch
    - When sample_frac < 1.0, a reproducible random fraction of windows is sampled per epoch
    - Chunks are interleaved at the index level (not just batch level)
    - Deterministic per epoch via seeding (base_seed + epoch * 10000)
    """

    def __init__(
        self,
        dataset: StreamingMultiChunkDataset,
        epoch: int = 0,
        seed: int = 42,
        sample_frac: float = 1.0,
        chunks_per_epoch: Optional[int] = None,
    ):
        if not (0.0 < sample_frac <= 1.0):
            raise ValueError(f"sample_frac must be in (0.0, 1.0], got {sample_frac}")
        self.dataset = dataset
        self.epoch = epoch
        self.base_seed = seed
        self.sample_frac = float(sample_frac)
        # When set (and sample_frac < 1.0), each epoch reads only this many randomly
        # chosen chunks. Unpacking a chunk is the main cost, so this bounds it per epoch.
        self.chunks_per_epoch = None if chunks_per_epoch is None else int(chunks_per_epoch)
        self._total_windows = len(dataset)
        if self._total_windows == 0:
            self.num_samples = 0
        elif self.sample_frac >= 1.0:
            self.num_samples = self._total_windows
        else:
            self.num_samples = max(1, int(round(self._total_windows * self.sample_frac)))

    def __iter__(self) -> Iterator[int]:
        # Create deterministic RNG for this epoch
        rng = np.random.default_rng(seed=self.base_seed + self.epoch * 10000)

        # Total windows per chunk
        chunk_counts = self.dataset._chunk_window_counts
        total = sum(chunk_counts)

        if total == 0:
            return iter([])

        if self.sample_frac < 1.0:
            # Choose which chunks this epoch reads (random per epoch, seeded)
            n_chunks = len(chunk_counts)
            if self.chunks_per_epoch is not None and self.chunks_per_epoch < n_chunks:
                active = sorted(rng.choice(n_chunks, size=self.chunks_per_epoch, replace=False).tolist())
            else:
                active = list(range(n_chunks))

            active_total = sum(chunk_counts[ci] for ci in active)
            if active_total == 0:
                return iter([])
            # Never ask for more windows than the chosen chunks contain
            target = min(self.num_samples, active_total)

            # Allocate target across the active chunks (largest-remainder method)
            exact = {ci: chunk_counts[ci] * target / active_total for ci in active}
            per_chunk_k = {ci: int(math.floor(exact[ci])) for ci in active}
            remainder = target - sum(per_chunk_k.values())
            if remainder > 0:
                order_r = sorted(active, key=lambda ci: (exact[ci] - per_chunk_k[ci], -ci), reverse=True)
                for ci in order_r[:remainder]:
                    if per_chunk_k[ci] < chunk_counts[ci]:
                        per_chunk_k[ci] += 1

            offsets = []
            running = 0
            for c in chunk_counts:
                offsets.append(running)
                running += c

            # Shuffle chunk order each epoch, then emit shuffled windows per chunk contiguously
            chunk_order = rng.permutation(active)
            indices: List[int] = []
            for ci in chunk_order:
                k = per_chunk_k[ci]
                if k <= 0:
                    continue
                local_selected = rng.choice(chunk_counts[ci], size=k, replace=False)
                offset = offsets[ci]
                indices.extend((offset + local_selected).tolist())
            return iter(indices)

        # Generate indices for ALL windows (full coverage per epoch)
        indices = []

        # For each chunk, shuffle its window indices
        for ci, chunk_n_windows in enumerate(chunk_counts):
            if chunk_n_windows == 0:
                continue
            chunk_indices = rng.permutation(chunk_n_windows)
            offset = sum(chunk_counts[:ci])
            global_indices = [offset + idx for idx in chunk_indices]
            indices.extend(global_indices)

        # Shuffle the combined indices to interleave chunks within epoch
        # This ensures mini-batches contain mixed chunk sources
        rng.shuffle(indices)

        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int):
        self.epoch = epoch


class FixedSubsetSampler(Sampler[int]):
    """Deterministic fixed subset sampler seeded only by `seed` (independent of epoch).

    Used for validation so that the exact same subset of up to `max_windows`
    windows is evaluated every epoch.
    """

    def __init__(
        self,
        num_total: int,
        max_windows: Optional[int] = None,
        seed: int = 42,
    ):
        self.num_total = int(num_total)
        self.max_windows = max_windows
        self.seed = int(seed)

        if self.num_total <= 0:
            self._indices: List[int] = []
        elif self.max_windows is None or self.max_windows <= 0 or self.num_total <= self.max_windows:
            self._indices = list(range(self.num_total))
        else:
            rng = np.random.default_rng(seed=self.seed)
            chosen = rng.choice(self.num_total, size=self.max_windows, replace=False)
            chosen.sort()
            self._indices = chosen.tolist()

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


class StreamingMultiChunkDatasetVal(Dataset):
    """Validation dataset that processes chunks sequentially (no interleaving needed).

    Uses the same lazy loading and bounded cache as training, but provides
    sequential access for deterministic validation.
    """

    def __init__(
        self,
        chunk_paths: List[Union[str, pathlib.Path]],
        window_len: int = 8,
        stride: int = 1,
        cache_size: int = 2,
    ):
        self.chunk_paths = [pathlib.Path(p) for p in chunk_paths]
        self.window_len = int(window_len)
        self.stride = int(stride)
        self.cache_size = cache_size

        # Build chunk metadata
        self._chunk_metadata: List[_ChunkMetadata] = []
        self._chunk_window_counts: List[int] = []
        self._chunk_offsets: List[int] = []  # global offset for each chunk
        self._total_windows = 0

        offset = 0
        for path in self.chunk_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Chunk not found: {path}")
            metadata = _get_chunk_metadata(path, self.window_len, self.stride)
            self._chunk_metadata.append(metadata)
            self._chunk_window_counts.append(metadata.num_windows)
            self._chunk_offsets.append(offset)
            offset += metadata.num_windows
            self._total_windows += metadata.num_windows

        if self._total_windows == 0:
            # Allow empty dataset - no valid windows
            pass

        # Cache for loaded chunk data
        self._cache = _ChunkCache(max_chunks=self.cache_size)

        # Lazy move labels cache (per chunk) - initialized on demand
        self._move_labels_cache: Dict[int, np.ndarray] = {}

        # Track pending unsaved move labels per chunk for batched disk writes
        self._pending_save_counts: Dict[str, int] = {}

        # Track last save time per chunk for time-based save policy
        self._last_save_times: Dict[str, float] = {}

    def __len__(self) -> int:
        return self._total_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._total_windows == 0:
            raise IndexError("Dataset is empty - no valid windows")

        # Map global index to chunk + local index
        chunk_idx = 0
        local_idx = idx
        for ci, (offset, count) in enumerate(zip(self._chunk_offsets, self._chunk_window_counts)):
            if idx < offset + count:
                chunk_idx = ci
                local_idx = idx - offset
                break

        return self._get_window_from_chunk(chunk_idx, local_idx)

    def _get_window_from_chunk(
        self,
        chunk_idx: int,
        local_window_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Load a specific window from a specific chunk."""
        metadata = self._chunk_metadata[chunk_idx]
        if local_window_idx >= metadata.num_windows:
            local_window_idx = metadata.num_windows - 1

        start_idx = int(metadata.window_starts[local_window_idx])

        chunk_data = self._cache.get(
            chunk_idx,
            self.chunk_paths[chunk_idx],
            self.window_len,
            self.stride
        )

        order = chunk_data["order"]
        pos_np = chunk_data["tensors"][start_idx : start_idx + self.window_len]
        white = float(chunk_data["white_elos"][start_idx])
        black = float(chunk_data["black_elos"][start_idx])
        label = int(chunk_data["outcomes"][start_idx])

        # Get move label from lazy cache (compute on demand)
        if chunk_idx not in self._move_labels_cache:
            self._move_labels_cache[chunk_idx] = _load_or_compute_move_labels(
                self.chunk_paths[chunk_idx], self.window_len, self.stride, chunk_data,
                self._chunk_metadata[chunk_idx]
            )
        move_label = _get_move_label_lazy(
            self._move_labels_cache[chunk_idx],
            local_window_idx,
            chunk_data,
            self.window_len,
            metadata.window_starts,
            self.chunk_paths[chunk_idx],
            self.stride,
            self._pending_save_counts,
            self._last_save_times
        )

        positions = torch.from_numpy(np.array(pos_np))
        white_elo = torch.tensor(white, dtype=torch.float32)
        black_elo = torch.tensor(black, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)
        return positions, white_elo, black_elo, label, move_label

    def close(self):
        """Explicitly close all cached chunks and flush pending move labels."""
        _flush_move_label_cache(self._move_labels_cache, self.chunk_paths, self.window_len, self.stride)
        self._cache.clear()


def discover_chunks(base_dir: Union[str, pathlib.Path], split: str) -> List[pathlib.Path]:
    """Discover chunk files for a given split using filesystem operations only.

    Expected structure: base_dir/batch_*/chunk_*/{split}_positions.npz
    or base_dir/{split}_positions.npz for single file.
    """
    base = pathlib.Path(base_dir)
    if not base.exists():
        raise FileNotFoundError(f"Base directory not found: {base}")

    # Check for manifest first
    manifest_path = base / f"{split}_chunks_manifest.json"
    if manifest_path.exists():
        import json
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        return [pathlib.Path(p) for p in manifest["chunks"]]

    # Otherwise, discover via glob
    pattern = f"**/{split}_positions.npz"
    chunks = list(base.glob(pattern))
    if not chunks:
        # Check for single file at base level
        single = base / f"{split}_positions.npz"
        if single.exists():
            chunks = [single]

    if not chunks:
        raise FileNotFoundError(f"No {split} chunks found in {base}")

    return sorted(chunks)