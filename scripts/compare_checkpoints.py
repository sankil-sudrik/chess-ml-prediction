"""Compare trained checkpoints on the same validation positions (no training).

Uses the same validation subset as train_sequence.py when given the same --seed,
--val_num_chunks, --val_max_windows, --window_len and --stride.

Example:
    python scripts/compare_checkpoints.py --val_npz VAL_MANIFEST \\
        --checkpoints old=old/best_checkpoint.pt new=new/best_checkpoint.pt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data.board_encoder import NUM_MOVE_ACTIONS, encode_move  # noqa: E402
from src.models.fast_move_derivation import _tensor_to_board  # noqa: E402
from src.models.sequence_outcome import SequenceOutcomeModel  # noqa: E402
from src.models.train_sequence import _load_chunk_paths, create_dataloaders  # noqa: E402

PLY_BINS = [("ply<=20", 0, 20), ("ply 21-60", 21, 60), ("ply>60", 61, 10**9)]
ELO_BINS = [("mover <1200", 0, 1199), ("mover 1200-1599", 1200, 1599),
            ("mover 1600-1999", 1600, 1999), ("mover 2000+", 2000, 10**9)]


def load_model(path: str, device: torch.device) -> SequenceOutcomeModel:
    """Load a checkpoint, detecting whether it has a spatial branch and its size."""
    state = torch.load(path, map_location=device)["model_state_dict"]
    model = SequenceOutcomeModel.for_state_dict(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith("move_head.") for k in missing):
        raise ValueError(f"{path}: missing {missing}, unexpected {unexpected}")
    model.has_moves = not missing
    return model.to(device).eval()


def legal_mask(boards: np.ndarray) -> torch.Tensor:
    """True for every legal action in each (8, 8, 18) board."""
    mask = torch.zeros(len(boards), NUM_MOVE_ACTIONS, dtype=torch.bool)
    for i, board in enumerate(boards):
        ids = [encode_move(m) for m in _tensor_to_board(board).legal_moves]
        mask[i, ids] = True
    return mask


def window_plies(dataset, indices) -> np.ndarray:
    """Ply of the last board in each selected window."""
    indices, out = np.asarray(indices), np.zeros(len(indices), dtype=np.int64)
    for path, meta, offset, count in zip(
        dataset.chunk_paths, dataset._chunk_metadata, dataset._chunk_offsets, dataset._chunk_window_counts
    ):
        here = (indices >= offset) & (indices < offset + count)
        if here.any():
            with np.load(path) as data:
                last = meta.window_starts[indices[here] - offset] + dataset.window_len - 1
                out[here] = data["plies"][last]
    return out


def topk_hits(logits: torch.Tensor, label: torch.Tensor) -> np.ndarray:
    """(N, 2) hits for top-1 and top-5; invalid labels (-1) never match."""
    top = logits.topk(5, dim=1).indices == label[:, None]
    return torch.stack([top[:, 0], top.any(1)], 1).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_npz", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--val_max_windows", type=int, default=20000)
    ap.add_argument("--val_num_chunks", type=int, default=20)
    ap.add_argument("--window_len", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--final_test", action="store_true",
                    help="Score one finished model on the test split (use once, at the very end)")
    ap.add_argument("--output", help="Optional JSON file for the results")
    args = ap.parse_args()

    chunks = _load_chunk_paths(args.val_npz)
    is_test = [p.name.startswith("test_") for p in chunks]
    if args.final_test:
        if not all(is_test) or len(args.checkpoints) != 1:
            ap.error("--final_test needs test split files only and exactly one checkpoint")
        print("FINAL TEST: one score for the finished model. Do not tune on this result.")
    elif any(is_test):
        ap.error("test split files are not allowed here; use validation files")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {n: load_model(p, device) for n, p in (c.split("=", 1) for c in args.checkpoints)}

    loader = create_dataloaders(
        chunks, chunks, args.batch_size, args.window_len, args.stride, 1, 0, seed=args.seed,
        val_max_windows=args.val_max_windows, val_num_chunks=args.val_num_chunks or None,
    )[1]
    probs = {n: [] for n in models}
    raw = {n: [] for n in models}
    legal = {n: [] for n in models}
    labels, moves, white, black, turn = [], [], [], [], []
    with torch.no_grad():
        for pos, w, b, y, mv in loader:
            mask = legal_mask(pos[:, -1].numpy()).to(device)
            mv_dev = mv.to(device)
            for name, model in models.items():
                out, move = model(pos.to(device), w.to(device), b.to(device))
                probs[name].append(out.softmax(1).cpu().numpy())
                raw[name].append(topk_hits(move, mv_dev))
                legal[name].append(topk_hits(move.masked_fill(~mask, float("-inf")), mv_dev))
            labels.append(y.numpy()); moves.append(mv.numpy())
            white.append(w.numpy()); black.append(b.numpy())
            turn.append(pos[:, -1, 0, 0, 12].numpy() > 0)
    y, mv, w, b, t = map(np.concatenate, (labels, moves, white, black, turn))
    plies = window_plies(loader.dataset, loader.sampler._indices)
    loader.dataset.close()
    mover, valid = np.where(t, w, b), mv >= 0

    results = {"positions": len(y), "valid_moves": int(valid.sum()), "models": {}}
    pct = lambda x: round(100 * float(np.mean(x)), 2) if len(x) else None  # noqa: E731

    def outcome_rows(correct):
        rows = {"outcome accuracy": pct(correct)}
        rows.update({f"  {n}": pct(correct[(plies >= lo) & (plies <= hi)]) for n, lo, hi in PLY_BINS})
        return rows

    # Equal ratings are predicted as a draw.
    rule = np.where(w > b, 2, np.where(b > w, 0, 1))
    results["models"]["higher rating"] = outcome_rows(rule == y)
    for name, model in models.items():
        p = np.concatenate(probs[name])
        pred = p.argmax(1)
        rows = outcome_rows(pred == y)
        rows["draw recall"] = pct(pred[y == 1] == 1)
        rows["outcome log loss"] = round(float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()), 4)
        if model.has_moves:
            r, l = np.concatenate(raw[name]), np.concatenate(legal[name])
            rows["move top-1"], rows["move top-5"] = pct(r[valid, 0]), pct(r[valid, 1])
            rows["move top-1 (legal only)"] = pct(l[valid, 0])
            rows["move top-5 (legal only)"] = pct(l[valid, 1])
            for n, lo, hi in ELO_BINS:
                rows[f"  top-1 legal, {n}"] = pct(l[valid & (mover >= lo) & (mover <= hi), 0])
        results["models"][name] = rows

    names = list(results["models"])
    keys = max(results["models"].values(), key=len)
    print(f"{results['positions']} positions, {results['valid_moves']} with a known next move")
    print(f"{'':34}" + "".join(f"{n:>15}" for n in names))
    for k in keys:
        cells = [results["models"][n].get(k) for n in names]
        print(f"{k:34}" + "".join(f"{'-' if c is None else c:>15}" for c in cells))
    if args.output:
        pathlib.Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
