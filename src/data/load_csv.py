# load_csv.py
"""
CSV loader for Kaggle chess dataset.
Produces the same standardized record format as ``process_pgn``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
import pandas as pd

from src.data.board_encoder import board_to_tensor, encode_move  # noqa: F401 (used downstream)
from src.data.inspect_pgn import parse_elo
from src.data.build_dataset import (
    OUTCOME_MAP,
    assign_game_split,
    compute_game_fingerprint,
)

# ---------------------------------------------------------------------------
# Helper: map Kaggle CSV result fields to the PGN result strings used by OUTCOME_MAP
# ---------------------------------------------------------------------------
def _csv_result_to_pgn(victory_status: str, winner: str) -> Optional[str]:
    """Translate Kaggle ``victory_status`` + ``winner`` to a PGN‑style result.
    Returns ``None`` for unrecognised or ambiguous entries.
    """
    vs = victory_status.lower()
    w = winner.lower()
    if vs == "draw":
        return "1/2-1/2"
    if vs in {"resign", "mate", "outoftime", "win"}:
        if w == "white":
            return "1-0"
        if w == "black":
            return "0-1"
    # Fallback: if a winner is provided but status is unknown/empty
    if w in {"white", "black"}:
        return "1-0" if w == "white" else "0-1"
    return None


def process_csv(
    csv_path: str | Path,
    min_plies: int = 10,
    min_rating: Optional[int] = None,
    max_rating_gap: Optional[int] = None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    sample_stride: int = 1,
    max_games: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse the Kaggle CSV and return a dict mirroring ``process_pgn``.

    The returned dict contains:
        - ``accepted_games``: list of standardized game records
        - ``rejection_counts``: counters for various failure modes
        - ``summary``: high‑level statistics (rows read, etc.)
    """
    df = pd.read_csv(csv_path)
    total_rows = len(df)

    # Counters mirroring PGN implementation plus CSV‑specific ones
    rejection_counts: Dict[str, int] = {
        "invalid_result": 0,
        "malformed_moves": 0,
        "missing_white_elo": 0,
        "missing_black_elo": 0,
        "below_min_rating": 0,
        "rating_gap_exceeded": 0,
        "short_game": 0,
        "duplicate_game": 0,
    }

    seen_fingerprints: Set[str] = set()
    accepted_games: List[Dict[str, Any]] = []
    processed = 0

    for idx, row in df.iterrows():
        if max_games is not None and processed >= max_games:
            break
        processed += 1

        # ---- Result handling ----
        result = _csv_result_to_pgn(str(row.get("victory_status", "")), str(row.get("winner", "")))
        if result is None or result not in OUTCOME_MAP:
            rejection_counts["invalid_result"] += 1
            continue

        # ---- Rating handling ----
        white_elo = parse_elo(row.get("white_rating"))
        black_elo = parse_elo(row.get("black_rating"))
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

        # ---- SAN parsing & move list ----
        san_str: str = str(row.get("moves", ""))
        board = chess.Board()
        move_objs: List[chess.Move] = []
        malformed = False
        for token in san_str.split():
            try:
                mv = board.parse_san(token)
                board.push(mv)
                move_objs.append(mv)
            except Exception:
                malformed = True
                break
        if malformed:
            rejection_counts["malformed_moves"] += 1
            continue

        # ---- Minimum plies ----
        if len(move_objs) < min_plies:
            rejection_counts["short_game"] += 1
            continue

        # ---- Fingerprint (canonical UCI) ----
        uci_seq = " ".join(m.uci() for m in move_objs)
        fingerprint = hashlib.sha256(uci_seq.encode("utf-8")).hexdigest()
        if fingerprint in seen_fingerprints:
            rejection_counts["duplicate_game"] += 1
            continue
        seen_fingerprints.add(fingerprint)

        # ---- Split assignment ----
        split = assign_game_split(
            fingerprint, train_ratio=train_ratio, val_ratio=val_ratio
        )

        game_id = str(row.get("id", f"csv_{processed}"))
        accepted_games.append(
            {
                "game_id": game_id,
                "fingerprint": fingerprint,
                "split": split,
                "white_elo": white_elo,
                "black_elo": black_elo,
                "result_str": result,
                "outcome_label": OUTCOME_MAP[result],
                "moves": move_objs,
            }
        )

    summary = {
        "total_rows": total_rows,
        "processed": processed,
        "accepted": len(accepted_games),
        "rejection_counts": rejection_counts,
    }
    return {"accepted_games": accepted_games, "summary": summary}

# End of file

