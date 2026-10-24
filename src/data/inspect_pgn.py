"""
inspect_pgn.py
==============
A command-line tool to inspect and summarize chess games from a PGN (Portable Game Notation) file.
Designed for the Chess ML Predictor pipeline to validate raw chess datasets before preprocessing.

Features:
- Counts total games in a PGN file.
- Extracts White and Black player Elo ratings, safely handling missing or non-numeric values.
  (Missing or invalid Elos are excluded from averages, never replaced with zero or fabricated).
- Extracts game results ('1-0', '0-1', '1/2-1/2', '*').
  ('*' is treated as an unfinished or undetermined game, separate from completed games or draws).
- Counts ply (half-moves) and full moves.
  (A ply is a single turn by White or Black; a full move is a numbered round. Games ending after
   White's move, e.g. 5 plies, report 5 plies and 2.5 full moves or 3rd turn ending on White).
- Safely handles malformed games and syntax errors without crashing the entire scan.
- Can be imported as a module or executed directly from the terminal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import chess.pgn


def parse_elo(elo_val: Optional[str]) -> Optional[int]:
    """
    Safely parse an Elo rating string into a positive integer.
    Returns None if missing, '?', '-', non-numeric, or non-positive.
    Does not guess, fabricate, or default to zero.
    """
    if elo_val is None:
        return None
    cleaned = str(elo_val).strip()
    if not cleaned or cleaned in ("?", "-", "none", "null"):
        return None
    try:
        val = int(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def inspect_game(game: chess.pgn.Game, game_index: int) -> Dict[str, Any]:
    """
    Inspect a single parsed chess.pgn.Game object and return a structured summary.
    """
    headers = game.headers
    white_player = headers.get("White", "Unknown")
    black_player = headers.get("Black", "Unknown")
    result = headers.get("Result", "*").strip()
    if not result:
        result = "*"
    
    white_elo = parse_elo(headers.get("WhiteElo"))
    black_elo = parse_elo(headers.get("BlackElo"))
    
    # Count plies (half-moves) and detect parse anomalies
    plies = 0
    parse_errors: List[str] = []
    
    if game.errors:
        for err in game.errors:
            parse_errors.append(str(err))
            
    try:
        node = game
        while node.variations:
            node = node.variation(0)
            plies += 1
    except Exception as exc:
        parse_errors.append(f"Error traversing moves: {exc}")

    # Full move representation:
    # A ply is 1 half-move. Full turns elapsed is plies / 2.
    # completed_full_turns: completed rounds where both played.
    # active_turn_number: the numbered move label (e.g. 5 plies ends on turn 3 White).
    completed_full_turns = plies // 2
    ended_on_color = "White" if (plies % 2 == 1) else ("Black" if plies > 0 else "None")
    full_turns_float = round(plies / 2.0, 1)

    # Check for missing crucial information or special statuses
    missing_fields: List[str] = []
    if white_elo is None:
        missing_fields.append("WhiteElo")
    if black_elo is None:
        missing_fields.append("BlackElo")
    if result not in ("1-0", "0-1", "1/2-1/2"):
        # Note: '*' is an unfinished / undetermined game, not an error, but noted
        missing_fields.append(f"ResultNotDecisive (got '{result}')")

    return {
        "game_index": game_index,
        "white": white_player,
        "black": black_player,
        "white_elo": white_elo,
        "black_elo": black_elo,
        "result": result,
        "plies": plies,
        "completed_full_turns": completed_full_turns,
        "full_turns_float": full_turns_float,
        "ended_on_color": ended_on_color,
        "missing_fields": missing_fields,
        "errors": parse_errors,
        "is_valid": len(parse_errors) == 0,
    }


def inspect_pgn_file(
    pgn_path: str | Path,
    max_games: Optional[int] = None,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Read and inspect all games in a PGN file.
    
    Args:
        pgn_path: Path to the PGN file to inspect.
        max_games: Optional limit on the number of games to inspect.
        verbose: If True, prints individual game summaries.
        
    Returns:
        A dictionary containing dataset statistics and game records.
    """
    path = Path(pgn_path)
    if not path.is_file():
        raise FileNotFoundError(f"PGN file not found: {path}")

    games_data: List[Dict[str, Any]] = []
    total_games = 0
    malformed_games = 0
    games_with_missing_ratings = 0
    results_distribution: Dict[str, int] = {}
    
    white_elos: List[int] = []
    black_elos: List[int] = []
    ply_counts: List[int] = []

    with open(path, mode="r", encoding="utf-8", errors="replace") as pgn_file:
        while True:
            if max_games is not None and total_games >= max_games:
                break
                
            try:
                game = chess.pgn.read_game(pgn_file)
            except Exception as e:
                malformed_games += 1
                if verbose:
                    print(f"Warning: Exception encountered reading game: {e}", file=sys.stderr)
                continue

            if game is None:
                # End of file reached
                break

            total_games += 1
            info = inspect_game(game, game_index=total_games)
            games_data.append(info)

            # Accumulate statistics
            res = info["result"]
            results_distribution[res] = results_distribution.get(res, 0) + 1

            if info["white_elo"] is not None:
                white_elos.append(info["white_elo"])
            if info["black_elo"] is not None:
                black_elos.append(info["black_elo"])
            if info["white_elo"] is None or info["black_elo"] is None:
                games_with_missing_ratings += 1

            ply_counts.append(info["plies"])

            if not info["is_valid"]:
                malformed_games += 1

            if verbose:
                white_str = f"{info['white']} ({info['white_elo'] or 'Unrated'})"
                black_str = f"{info['black']} ({info['black_elo'] or 'Unrated'})"
                print(
                    f"[{total_games}] {white_str} vs {black_str} | Result: {info['result']} "
                    f"| Plies: {info['plies']} (Full turns: {info['full_turns_float']}, ended on {info['ended_on_color']})"
                )
                if info["missing_fields"]:
                    print(f"     Notes/Missing: {', '.join(info['missing_fields'])}")
                if info["errors"]:
                    print(f"     Errors: {', '.join(info['errors'])}")

    avg_white_elo = round(sum(white_elos) / len(white_elos), 1) if white_elos else None
    avg_black_elo = round(sum(black_elos) / len(black_elos), 1) if black_elos else None
    avg_plies = round(sum(ply_counts) / len(ply_counts), 1) if ply_counts else None
    avg_full_moves = round(avg_plies / 2.0, 1) if avg_plies is not None else None

    # Count decisively finished vs unfinished games
    decisive_results = {k: v for k, v in results_distribution.items() if k in ("1-0", "0-1", "1/2-1/2")}
    unfinished_count = results_distribution.get("*", 0)

    summary = {
        "file": str(path),
        "total_games_read": total_games,
        "malformed_games": malformed_games,
        "games_with_missing_ratings": games_with_missing_ratings,
        "results_distribution": results_distribution,
        "unfinished_games": unfinished_count,
        "decisive_games": sum(decisive_results.values()),
        "avg_white_elo": avg_white_elo,
        "avg_black_elo": avg_black_elo,
        "avg_plies": avg_plies,
        "avg_full_moves": avg_full_moves,
        "games": games_data,
    }
    return summary


def main() -> None:
    """Command-line interface entry point."""
    parser = argparse.ArgumentParser(
        description="Inspect a chess PGN file and summarize player ratings, results, moves, and missing data."
    )
    parser.add_argument("pgn_path", type=str, help="Path to the .pgn file to inspect.")
    parser.add_argument(
        "--max-games",
        "-n",
        type=int,
        default=None,
        help="Optional maximum number of games to inspect.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print details for each individual game.",
    )

    args = parser.parse_args()

    try:
        report = inspect_pgn_file(args.pgn_path, max_games=args.max_games, verbose=args.verbose)
    except Exception as exc:
        print(f"Error inspecting PGN: {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 55)
    print("               PGN INSPECTION REPORT")
    print("=" * 55)
    print(f"File:                      {report['file']}")
    print(f"Total Games Read:          {report['total_games_read']}")
    print(f"Results Distribution:      {report['results_distribution']}")
    print(f"  - Decisive/Completed:    {report['decisive_games']}")
    print(f"  - Unfinished/Unknown (*):{report['unfinished_games']}")
    print(f"Games w/ Missing Ratings:  {report['games_with_missing_ratings']}")
    print(f"Malformed/Corrupted Games: {report['malformed_games']}")
    print(f"Average White Elo:         {report['avg_white_elo'] or 'N/A'}")
    print(f"Average Black Elo:         {report['avg_black_elo'] or 'N/A'}")
    print(f"Average Plies per Game:    {report['avg_plies'] or 'N/A'}")
    print(f"Average Full Turns (moves):{report['avg_full_moves'] or 'N/A'}")
    print("=" * 55)


if __name__ == "__main__":
    main()
