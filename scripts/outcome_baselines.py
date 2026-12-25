"""How much of the outcome accuracy comes from simple facts? (CPU only)

Fits small models on training positions and scores them on the same validation
positions as train_sequence.py and compare_checkpoints.py:

* always the most common result
* ratings only (logistic regression)
* ratings + piece counts (logistic regression)
* ratings + piece counts (boosted trees)

It also counts how many different games one training epoch really contains.

Example:
    python scripts/outcome_baselines.py --train_npz TRAIN_MANIFEST --val_npz VAL_MANIFEST
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.models.sequence_dataset import StreamingSampler  # noqa: E402
from src.models.train_sequence import _load_chunk_paths, create_dataloaders  # noqa: E402

PLY_BINS = [("ply<=20", 0, 20), ("ply 21-60", 21, 60), ("ply>60", 61, 10**9)]
PIECE_VALUES = np.array([1, 3, 3, 5, 9])
RATING_COLS = 3  # the first columns of the feature table


def fixed_subset(chunks, args, max_windows):
    """The fixed positions train_sequence.py would validate on, for any chunks."""
    loader = create_dataloaders(
        chunks, chunks, 1, args.window_len, args.stride, 1, 0, seed=args.seed,
        val_max_windows=max_windows, val_num_chunks=args.num_chunks or None,
    )[1]
    return loader.dataset, np.asarray(loader.sampler._indices)


def features(tensors, white, black, plies):
    """Ratings first, then what a simple piece count can see."""
    counts = tensors[..., :12].sum(axis=(1, 2)).astype(np.float64)
    w, b = counts[:, :5], counts[:, 6:11]  # kings are left out
    balance = (w - b) @ PIECE_VALUES
    total = (w + b) @ PIECE_VALUES
    return np.column_stack([
        white - black, np.abs(white - black), (white + black) / 2,
        w - b, balance, np.abs(balance), total, balance / (total + 5),
        tensors[:, 0, 0, 12], plies,
    ])


def load_positions(dataset, indices):
    """Features, results, plies and game keys for the last board of each window."""
    parts = []
    for path, meta, offset, count in zip(
        dataset.chunk_paths, dataset._chunk_metadata, dataset._chunk_offsets, dataset._chunk_window_counts
    ):
        here = indices[(indices >= offset) & (indices < offset + count)] - offset
        if not len(here):
            continue
        last = meta.window_starts[here] + dataset.window_len - 1
        with np.load(path) as data:
            plies = data["plies"][last]
            x = features(data["tensors"][last], data["white_elos"][last].astype(float),
                         data["black_elos"][last].astype(float), plies)
            games = np.array([f"{path}|{g}" for g in data["game_ids"][last]])
            parts.append((x, data["outcomes"][last].astype(int), plies, games))
    return [np.concatenate(p) for p in zip(*parts)]


def games_per_epoch(dataset, args, epoch):
    """(positions, different games) that the training sampler picks in one epoch."""
    sampler = StreamingSampler(dataset, epoch=epoch, seed=args.seed,
                               sample_frac=args.train_sample_frac,
                               chunks_per_epoch=args.train_chunks_per_epoch or None)
    picked = np.fromiter(iter(sampler), dtype=np.int64)
    ends = np.cumsum(dataset._chunk_window_counts)
    chunk_of = np.searchsorted(ends, picked, side="right")
    games = 0
    for ci in np.unique(chunk_of):
        meta = dataset._chunk_metadata[ci]
        local = picked[chunk_of == ci] - (ends[ci] - dataset._chunk_window_counts[ci])
        with np.load(dataset.chunk_paths[ci]) as data:
            games += len(np.unique(data["game_ids"][meta.window_starts[local]]))
    return len(picked), games


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_npz", required=True)
    ap.add_argument("--val_npz", required=True)
    ap.add_argument("--fit_positions", type=int, default=200000)
    ap.add_argument("--val_max_windows", type=int, default=20000)
    ap.add_argument("--num_chunks", type=int, default=20, help="Files read per split (same as --val_num_chunks)")
    ap.add_argument("--window_len", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_sample_frac", type=float, default=0.01)
    ap.add_argument("--train_chunks_per_epoch", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=3, help="Epochs to count games for")
    ap.add_argument("--output", help="Optional JSON file for the results")
    args = ap.parse_args()

    train_chunks, val_chunks = _load_chunk_paths(args.train_npz), _load_chunk_paths(args.val_npz)
    if any(p.name.startswith("test_") for p in train_chunks + val_chunks):
        ap.error("test split files are not allowed here")

    print("Reading validation positions...", flush=True)
    x_val, y_val, ply, games = load_positions(*fixed_subset(val_chunks, args, args.val_max_windows))
    print("Reading training positions...", flush=True)
    x_fit, y_fit, _, fit_games = load_positions(*fixed_subset(train_chunks, args, args.fit_positions))

    trees = HistGradientBoostingClassifier(random_state=args.seed, max_iter=200, learning_rate=0.05,
                                           min_samples_leaf=200)
    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))  # noqa: E731
    models = {"ratings": (logreg(), RATING_COLS), "+pieces": (logreg(), None), "+pieces trees": (trees, None)}

    freq = np.bincount(y_fit, minlength=3) / len(y_fit)
    probs = {"most common": np.tile(freq, (len(y_val), 1))}
    for name, (model, cols) in models.items():
        print(f"Fitting {name}...", flush=True)
        model.fit(x_fit[:, :cols], y_fit)
        probs[name] = model.predict_proba(x_val[:, :cols])

    results = {"positions": len(y_val), "val_games": len(np.unique(games)),
               "fit_positions": len(y_fit), "fit_games": len(np.unique(fit_games)), "models": {}}
    for name, p in probs.items():
        pred = p.argmax(1)
        ok = pred == y_val
        rows = {"outcome accuracy": 100 * ok.mean()}
        for n, lo, hi in PLY_BINS:
            m = (ply >= lo) & (ply <= hi)
            rows[f"  {n}"] = 100 * ok[m].mean() if m.any() else float("nan")
        rows["draw recall"] = 100 * (pred[y_val == 1] == 1).mean() if (y_val == 1).any() else float("nan")
        rows["outcome log loss"] = log_loss(y_val, p, labels=[0, 1, 2])
        results["models"][name] = {k: round(float(v), 4) for k, v in rows.items()}

    print(f"\n{len(y_val)} validation positions from {results['val_games']} games; "
          f"fitted on {len(y_fit)} positions from {results['fit_games']} games")
    print(f"{'':20}" + "".join(f"{n:>16}" for n in probs))
    for k in rows:
        digits = 4 if k == "outcome log loss" else 2
        print(f"{k:20}" + "".join(f"{results['models'][n][k]:>16.{digits}f}" for n in probs))

    if args.epochs:
        print("\nGames in each training epoch:", flush=True)
        # Metadata of every training file was already read above and is reused here.
        from src.models.sequence_dataset import StreamingMultiChunkDataset
        dataset = StreamingMultiChunkDataset(train_chunks, args.window_len, args.stride, 1)
        results["epochs"] = []
        for e in range(args.epochs):
            n, g = games_per_epoch(dataset, args, e)
            results["epochs"].append({"positions": n, "games": g})
            print(f"  epoch {e + 1}: {n:,} positions from {g:,} different games ({n / g:.1f} per game)", flush=True)
    if args.output:
        pathlib.Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
