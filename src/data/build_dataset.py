"""
build_dataset.py
================
Processes raw PGN games into machine-learning ready datasets with:
- Strict game validation and rejection logging (unfinished, missing/invalid ratings, short games, syntax errors).
- Exact game deduplication based on normalized move sequences.
- Deterministic, leakage-safe train/val/test whole-game splitting (default: 80/10/10).
- Position and move extraction (outcome examples and moving-player rating conditioned move examples).
- Memory-conscious serialization to compressed NPZ (for 8x8x18 board tensors & metadata)
  and CSV (for move prediction records).
"""

from __future__ import annotations

import argparse
import hashlib
from io import StringIO
from pathlib import Path
import sys

# Ensure repository root is on sys.path for direct CLI execution
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from typing import Any, Dict, List, Optional, Set, Tuple
import chess.pgn
import numpy as np
import pandas as pd

from src.data.board_encoder import board_to_tensor, encode_move
from src.data.inspect_pgn import parse_elo

# Outcome mapping: 0 = Black win, 1 = Draw, 2 = White win
OUTCOME_MAP = {
    "0-1": 0,
    "1/2-1/2": 1,
    "1-0": 2,
}


def compute_game_fingerprint(game: chess.pgn.Game) -> Tuple[str, List[chess.Move]]:
    """
    Extract a normalized move sequence and fingerprint for exact deduplication.
    Uses canonical UCI move strings to generate a stable SHA-256 hash.
    """
    moves: List[chess.Move] = []
    node = game
    while node.variations:
        node = node.variation(0)
        moves.append(node.move)

    uci_seq = " ".join(m.uci() for m in moves)
    fingerprint = hashlib.sha256(uci_seq.encode("utf-8")).hexdigest()
    return fingerprint, moves


def get_game_id(game: chess.pgn.Game, fallback_idx: int) -> str:
    """Return a unique game ID based on headers (e.g. Site/Lichess URL) or fallback index."""
    site = game.headers.get("Site", "").strip()
    if site and site.startswith("http"):
        return site.split("/")[-1]
    return f"game_{fallback_idx:07d}"


def assign_game_split(
    game_id_or_fingerprint: str,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    salt: str = "chess_ml_split_v1"
) -> str:
    """
    Deterministically assign a game to 'train', 'val', or 'test' based on hash.
    Guarantees consistent splits across runs without random seeds or position leakage.
    """
    key = f"{salt}:{game_id_or_fingerprint}"
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    val = int(digest[:8], 16) / 0xFFFFFFFF

    if val < train_ratio:
        return "train"
    elif val < train_ratio + val_ratio:
        return "val"
    else:
        return "test"


def process_pgn(
    pgn_source: str | Path | StringIO,
    min_plies: int = 10,
    min_rating: Optional[int] = None,
    max_rating_gap: Optional[int] = None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    sample_stride: int = 1,
    max_games: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Parse games from PGN, filter/sanitize, deduplicate, split whole games,
    and generate outcome & move examples.
    """
    if isinstance(pgn_source, (str, Path)):
        pgn_file = open(pgn_source, "r", encoding="utf-8", errors="replace")
        close_file = True
    else:
        pgn_file = pgn_source
        close_file = False

    rejection_counts: Dict[str, int] = {
        "corrupted_syntax": 0,
        "unfinished_game": 0,
        "missing_white_elo": 0,
        "missing_black_elo": 0,
        "short_game": 0,
        "below_min_rating": 0,
        "rating_gap_exceeded": 0,
        "duplicate_game": 0,
    }

    seen_fingerprints: Set[str] = set()
    accepted_games: List[Dict[str, Any]] = []
    total_games_read = 0

    try:
        while True:
            if max_games is not None and total_games_read >= max_games:
                break

            try:
                game = chess.pgn.read_game(pgn_file)
            except Exception:
                rejection_counts["corrupted_syntax"] += 1
                total_games_read += 1
                continue

            if game is None:
                break

            total_games_read += 1
            headers = game.headers
            result = headers.get("Result", "*").strip()

            # 1. Result Check
            if result not in OUTCOME_MAP:
                rejection_counts["unfinished_game"] += 1
                continue

            # 2. Rating Checks (require valid positive integer ratings for both players)
            white_elo = parse_elo(headers.get("WhiteElo"))
            black_elo = parse_elo(headers.get("BlackElo"))

            if white_elo is None:
                rejection_counts["missing_white_elo"] += 1
                continue
            if black_elo is None:
                rejection_counts["missing_black_elo"] += 1
                continue

            if min_rating is not None and (white_elo < min_rating or black_elo < min_rating):
                rejection_counts["below_min_rating"] += 1
                continue

            if max_rating_gap is not None and abs(white_elo - black_elo) > max_rating_gap:
                rejection_counts["rating_gap_exceeded"] += 1
                continue

            # 3. Move parsing & length check
            try:
                fingerprint, moves = compute_game_fingerprint(game)
            except Exception:
                rejection_counts["corrupted_syntax"] += 1
                continue

            if len(moves) < min_plies:
                rejection_counts["short_game"] += 1
                continue

            # 4. Exact Deduplication
            if fingerprint in seen_fingerprints:
                rejection_counts["duplicate_game"] += 1
                continue

            seen_fingerprints.add(fingerprint)
            game_id = get_game_id(game, fallback_idx=total_games_read)

            # 5. Whole-Game Split Assignment
            split = assign_game_split(
                fingerprint, train_ratio=train_ratio, val_ratio=val_ratio
            )

            accepted_games.append({
                "game_id": game_id,
                "fingerprint": fingerprint,
                "split": split,
                "white_elo": white_elo,
                "black_elo": black_elo,
                "result_str": result,
                "outcome_label": OUTCOME_MAP[result],
                "moves": moves,
            })
    finally:
        if close_file:
            pgn_file.close()

    # Extract position and move examples per split
    datasets: Dict[str, Dict[str, List[Any]]] = {
        "train": {"positions": [], "moves": []},
        "val": {"positions": [], "moves": []},
        "test": {"positions": [], "moves": []},
    }

    split_game_counts = {"train": 0, "val": 0, "test": 0}

    for g in accepted_games:
        split = g["split"]
        split_game_counts[split] += 1

        board = chess.Board()
        game_id = g["game_id"]
        white_elo = g["white_elo"]
        black_elo = g["black_elo"]
        outcome_label = g["outcome_label"]

        for ply_idx, move in enumerate(g["moves"]):
            # Active moving player's rating before the move is played
            moving_player_elo = white_elo if board.turn == chess.WHITE else black_elo
            fen_before = board.fen()

            # Record move example from position immediately prior to move
            move_action_id = encode_move(move)
            datasets[split]["moves"].append({
                "game_id": game_id,
                "ply": ply_idx,
                "turn": 1 if board.turn == chess.WHITE else 0,
                "moving_player_elo": moving_player_elo,
                "move_uci": move.uci(),
                "move_action_id": move_action_id,
                "fen": fen_before,
            })

            # Record position outcome evaluation example (subsampled with stride)
            if ply_idx % sample_stride == 0:
                datasets[split]["positions"].append({
                    "game_id": game_id,
                    "ply": ply_idx,
                    "turn": 1 if board.turn == chess.WHITE else 0,
                    "white_elo": white_elo,
                    "black_elo": black_elo,
                    "outcome": outcome_label,
                    "fen": fen_before,
                    "board_tensor": board_to_tensor(board),
                })

            board.push(move)

    summary = {
        "total_games_read": total_games_read,
        "total_accepted_games": len(accepted_games),
        "split_game_counts": split_game_counts,
        "rejection_counts": rejection_counts,
        "datasets": datasets,
    }
    return summary


def save_dataset_split(
    split_name: str,
    split_data: Dict[str, List[Any]],
    output_dir: str | Path,
) -> Dict[str, Path]:
    """
    Save position and move datasets for a single split.
    - Positions are saved as a compressed NPZ file containing:
        - `tensors`: np.ndarray of shape (N, 8, 8, 18), dtype uint8
        - `outcomes`: np.ndarray of shape (N,), dtype int8
        - `turns`: np.ndarray of shape (N,), dtype int8
        - `white_elos`: np.ndarray of shape (N,), dtype int16
        - `black_elos`: np.ndarray of shape (N,), dtype int16
        - `plies`: np.ndarray of shape (N,), dtype int16
        - `game_ids`: np.ndarray of shape (N,), dtype object/str
        - `fens`: np.ndarray of shape (N,), dtype object/str
    - Moves are saved as a CSV file with columns:
        `game_id`, `ply`, `turn`, `moving_player_elo`, `move_uci`, `move_action_id`, `fen`
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    positions = split_data.get("positions", [])
    moves = split_data.get("moves", [])

    created_files: Dict[str, Path] = {}

    # 1. Save positions to NPZ
    pos_path = out_dir / f"{split_name}_positions.npz"
    if positions:
        tensors = np.stack([p["board_tensor"] for p in positions], axis=0).astype(np.uint8)
        outcomes = np.array([p["outcome"] for p in positions], dtype=np.int8)
        turns = np.array([p["turn"] for p in positions], dtype=np.int8)
        white_elos = np.array([p["white_elo"] for p in positions], dtype=np.int16)
        black_elos = np.array([p["black_elo"] for p in positions], dtype=np.int16)
        plies = np.array([p["ply"] for p in positions], dtype=np.int16)
        game_ids = np.array([p["game_id"] for p in positions], dtype=object)
        fens = np.array([p["fen"] for p in positions], dtype=object)

        np.savez_compressed(
            pos_path,
            tensors=tensors,
            outcomes=outcomes,
            turns=turns,
            white_elos=white_elos,
            black_elos=black_elos,
            plies=plies,
            game_ids=game_ids,
            fens=fens,
        )
    else:
        # Create empty placeholder array structures if split has 0 examples
        np.savez_compressed(
            pos_path,
            tensors=np.zeros((0, 8, 8, 18), dtype=np.uint8),
            outcomes=np.zeros((0,), dtype=np.int8),
            turns=np.zeros((0,), dtype=np.int8),
            white_elos=np.zeros((0,), dtype=np.int16),
            black_elos=np.zeros((0,), dtype=np.int16),
            plies=np.zeros((0,), dtype=np.int16),
            game_ids=np.zeros((0,), dtype=object),
            fens=np.zeros((0,), dtype=object),
        )
    created_files["positions"] = pos_path

    # 2. Save moves to CSV
    moves_path = out_dir / f"{split_name}_moves.csv"
    if moves:
        df_moves = pd.DataFrame(moves)
    else:
        df_moves = pd.DataFrame(
            columns=["game_id", "ply", "turn", "moving_player_elo", "move_uci", "move_action_id", "fen"]
        )
    df_moves.to_csv(moves_path, index=False)
    created_files["moves"] = moves_path

    return created_files


def save_processed_dataset(
    summary: Dict[str, Any],
    output_dir: str | Path,
) -> Dict[str, Dict[str, Path]]:
    """Save all splits ('train', 'val', 'test') to output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result_files: Dict[str, Dict[str, Path]] = {}
    for split in ("train", "val", "test"):
        split_data = summary["datasets"].get(split, {"positions": [], "moves": []})
        result_files[split] = save_dataset_split(split, split_data, out_dir)

    return result_files


def main() -> None:
    """Command-line interface entry point for dataset processing."""
    parser = argparse.ArgumentParser(
        description="Process a chess PGN file into machine-learning datasets (NPZ for positions, CSV for moves)."
    )
    parser.add_argument("pgn_path", type=str, help="Path to input PGN file.")
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="data/processed",
        help="Directory to save processed datasets (default: data/processed).",
    )
    parser.add_argument(
        "--min-plies",
        type=int,
        default=10,
        help="Minimum half-moves (plies) required per game (default: 10).",
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=1,
        help="Subsample stride for positions (default: 1, every ply).",
    )
    parser.add_argument(
        "--max-games",
        "-n",
        type=int,
        default=None,
        help="Optional maximum number of games to read from PGN.",
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=None,
        help="Optional minimum Elo rating filter for both players.",
    )
    parser.add_argument(
        "--max-rating-gap",
        type=int,
        default=None,
        help="Optional maximum Elo difference between players.",
    )

    args = parser.parse_args()

    pgn_path = Path(args.pgn_path)
    if not pgn_path.is_file():
        print(f"Error: PGN file not found: {pgn_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading and processing PGN: {pgn_path}")
    summary = process_pgn(
        pgn_source=pgn_path,
        min_plies=args.min_plies,
        sample_stride=args.sample_stride,
        max_games=args.max_games,
        min_rating=args.min_rating,
        max_rating_gap=args.max_rating_gap,
    )

    out_dir = Path(args.output_dir)
    saved_files = save_processed_dataset(summary, out_dir)

    print("\n" + "=" * 60)
    print("             DATASET BUILD SUMMARY")
    print("=" * 60)
    print(f"Total Games Read:         {summary['total_games_read']}")
    print(f"Total Accepted Games:     {summary['total_accepted_games']}")
    print(f"Rejection Breakdown:")
    for reason, count in summary["rejection_counts"].items():
        if count > 0:
            print(f"  - {reason:20s}: {count}")
    print(f"Split Game Distribution:  {summary['split_game_counts']}")
    print("-" * 60)
    print("Saved Datasets:")
    for split, paths in saved_files.items():
        pos_count = len(summary["datasets"][split]["positions"])
        move_count = len(summary["datasets"][split]["moves"])
        print(f"  [{split.upper():5s}] -> {pos_count} positions ({paths['positions']})")
        print(f"            {move_count} moves     ({paths['moves']})")
    print("=" * 60)


if __name__ == "__main__":
    main()
