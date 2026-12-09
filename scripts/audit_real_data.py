#!/usr/bin/env python3
"""
Real Data Audit Script for Chess Multi-Task Model

Run this on Kaggle (or wherever the real NPZ chunks are) to verify:
- NPZ structure and required arrays
- FEN validity
- game_id integrity and potential truncation/collisions
- Ply ordering and continuity
- FEN-derived next-move target correctness
- sample_stride compatibility
- Game/chunk boundary handling
- Valid/missing next-move label counts and percentages
- Outcome class distribution
- Move-label distribution
- Actual memory use on a small number of real chunks

Usage:
    python scripts/audit_real_data.py --data-dir /path/to/processed/data --split train --max-chunks 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import chess

# Ensure repo root on path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.board_encoder import encode_move


def load_npz_info(path: Path) -> Dict[str, Any]:
    """Load NPZ file info without fully loading all arrays into RAM."""
    with np.load(path, mmap_mode='r', allow_pickle=False) as data:
        info = {
            "path": str(path),
            "files": list(data.files),
            "shape": {k: data[k].shape for k in data.files},
            "dtype": {k: str(data[k].dtype) for k in data.files},
        }
    return info


def verify_fens(fens: np.ndarray, max_check: int = 1000) -> Dict[str, Any]:
    """Verify FEN validity - check a sample or all if small."""
    n = len(fens)
    check_n = min(n, max_check)
    invalid = []
    for i in range(check_n):
        try:
            chess.Board(str(fens[i]))
        except Exception as e:
            invalid.append({"index": i, "fen": str(fens[i])[:100], "error": str(e)})
    return {
        "total_fens": n,
        "checked": check_n,
        "invalid_count": len(invalid),
        "invalid_examples": invalid[:10],
    }


def verify_game_ids(game_ids: np.ndarray) -> Dict[str, Any]:
    """Check game_id integrity - truncation, collisions, format."""
    ids = [str(gid) for gid in game_ids]
    unique_ids = set(ids)
    n_total = len(ids)
    n_unique = len(unique_ids)

    # Check for truncation (game_XXXXXXX format max 7 digits)
    truncated = []
    for uid in unique_ids:
        if uid.startswith("game_") and len(uid) != 12:
            truncated.append(uid)
        elif uid.startswith("game_") and len(uid) == 12:
            try:
                int(uid[5:])
            except ValueError:
                truncated.append(uid)

    # Count occurrences
    from collections import Counter
    counts = Counter(ids)
    max_count = max(counts.values()) if counts else 0
    games_with_multiple = sum(1 for v in counts.values() if v > 1)

    return {
        "total_entries": n_total,
        "unique_games": n_unique,
        "truncation_suspects": truncated[:20],
        "max_positions_per_game": max_count,
        "games_with_multiple_positions": games_with_multiple,
    }


def verify_ply_ordering(game_ids: np.ndarray, plies: np.ndarray) -> Dict[str, Any]:
    """Verify positions are correctly ordered by (game_id, ply) and continuous."""
    order = np.lexsort((plies, game_ids))
    sorted_gids = game_ids[order]
    sorted_plies = plies[order]

    issues = []

    # Check for ply gaps within games
    unique_ids, start_idxs, counts = np.unique(sorted_gids, return_index=True, return_counts=True)
    for gid, start, cnt in zip(unique_ids, start_idxs, counts):
        game_plies = sorted_plies[start:start+cnt]
        expected = np.arange(cnt)
        if not np.array_equal(game_plies, expected):
            # Find first mismatch
            for i, (actual, exp) in enumerate(zip(game_plies, expected)):
                if actual != exp:
                    issues.append({
                        "game_id": str(gid),
                        "position_in_game": i,
                        "expected_ply": int(exp),
                        "actual_ply": int(actual),
                    })
                    break

    # Check for ply resets (should not happen if ordered correctly)
    prev_gid = None
    for gid, ply in zip(sorted_gids, sorted_plies):
        if gid == prev_gid and ply == 0:
            issues.append({
                "type": "ply_reset",
                "game_id": str(gid),
                "message": "Ply reset to 0 within same game_id"
            })
        prev_gid = gid

    return {
        "total_positions": len(game_ids),
        "unique_games": len(unique_ids),
        "ply_gap_issues": issues[:20],
        "is_correctly_ordered": len(issues) == 0,
    }


def verify_next_move_targets(
    fens: np.ndarray,
    game_ids: np.ndarray,
    plies: np.ndarray,
    window_len: int = 8,
    stride: int = 1,
    max_windows: int = 1000
) -> Dict[str, Any]:
    """Verify FEN-derived next-move targets are correct."""
    order = np.lexsort((plies, game_ids))
    sorted_fens = fens[order]
    sorted_gids = game_ids[order]
    sorted_plies = plies[order]

    # Group by game
    unique_ids, start_idxs, counts = np.unique(sorted_gids, return_index=True, return_counts=True)

    total_windows = 0
    valid_moves = 0
    invalid_moves = 0
    missing_fens = 0
    boundary_crossings = 0
    move_distribution = {}

    for gid, start, cnt in zip(unique_ids, start_idxs, counts):
        if cnt < window_len:
            continue
        n_windows = (cnt - window_len) // stride + 1
        total_windows += n_windows

        for w_start in range(0, cnt - window_len + 1, stride):
            last_idx = start + w_start + window_len - 1
            next_idx = start + w_start + window_len

            # Check if next position is in same game
            if next_idx >= start + cnt:
                boundary_crossings += 1
                invalid_moves += 1
                continue

            # Check if FENs exist
            if last_idx >= len(sorted_fens) or next_idx >= len(sorted_fens):
                missing_fens += 1
                invalid_moves += 1
                continue

            fen_from = str(sorted_fens[last_idx])
            fen_to = str(sorted_fens[next_idx])

            try:
                board_from = chess.Board(fen_from)
                board_to = chess.Board(fen_to)
                found = False
                for move in board_from.legal_moves:
                    board_from.push(move)
                    if board_from.fen() == board_to.fen():
                        board_from.pop()
                        action_id = encode_move(move)
                        move_distribution[action_id] = move_distribution.get(action_id, 0) + 1
                        valid_moves += 1
                        found = True
                        break
                    board_from.pop()
                if not found:
                    invalid_moves += 1
            except Exception:
                invalid_moves += 1

            if valid_moves + invalid_moves >= max_windows:
                break
        if valid_moves + invalid_moves >= max_windows:
            break

    return {
        "total_windows_checked": valid_moves + invalid_moves,
        "valid_next_moves": valid_moves,
        "invalid_next_moves": invalid_moves,
        "missing_fens": missing_fens,
        "game_boundary_crossings": boundary_crossings,
        "valid_pct": (valid_moves / (valid_moves + invalid_moves) * 100) if (valid_moves + invalid_moves) > 0 else 0,
        "unique_move_actions": len(move_distribution),
        "top_moves": dict(sorted(move_distribution.items(), key=lambda x: -x[1])[:20]),
    }


def verify_sample_stride_compatibility(
    fens: np.ndarray,
    game_ids: np.ndarray,
    plies: np.ndarray,
    sample_stride: int,
    window_len: int,
    stride: int
) -> Dict[str, Any]:
    """Verify that sample_stride used in build_dataset is compatible with move-target derivation."""
    order = np.lexsort((plies, game_ids))
    sorted_gids = game_ids[order]
    sorted_plies = plies[order]

    # The build_dataset stores positions at ply_idx % sample_stride == 0
    # Our windows use consecutive positions (stride=1 within window)
    # This means window positions are NOT necessarily consecutive in original game

    # For move label derivation to work, the window must contain
    # sample_stride-separated positions, and the "next" position
    # must also be at a sample_stride boundary

    unique_ids, start_idxs, counts = np.unique(sorted_gids, return_index=True, return_counts=True)

    compatible_windows = 0
    incompatible_windows = 0

    for gid, start, cnt in zip(unique_ids, start_idxs, counts):
        if cnt < window_len:
            continue
        game_plies = sorted_plies[start:start+cnt]

        for w_start in range(0, cnt - window_len + 1, stride):
            last_idx = start + w_start + window_len - 1
            next_idx = start + w_start + window_len

            if next_idx >= start + cnt:
                incompatible_windows += 1
                continue

            last_ply = game_plies[w_start + window_len - 1]
            next_ply = game_plies[w_start + window_len]

            # Check if both are on sample_stride boundaries
            if last_ply % sample_stride == 0 and next_ply % sample_stride == 0:
                compatible_windows += 1
            else:
                incompatible_windows += 1

    return {
        "sample_stride": sample_stride,
        "window_len": window_len,
        "stride": stride,
        "compatible_windows": compatible_windows,
        "incompatible_windows": incompatible_windows,
        "compatibility_pct": (compatible_windows / (compatible_windows + incompatible_windows) * 100) if (compatible_windows + incompatible_windows) > 0 else 0,
        "note": "Move labels require both window end and next position to be sampled",
    }


def verify_outcome_distribution(outcomes: np.ndarray) -> Dict[str, Any]:
    """Verify outcome class distribution."""
    unique, counts = np.unique(outcomes, return_counts=True)
    dist = {int(k): int(v) for k, v in zip(unique, counts)}
    total = sum(counts)
    return {
        "distribution": dist,
        "total": int(total),
        "percentages": {k: round(v/total*100, 2) for k, v in dist.items()},
    }


def verify_move_label_distribution(
    fens: np.ndarray,
    game_ids: np.ndarray,
    plies: np.ndarray,
    window_len: int = 8,
    stride: int = 1,
    max_check: int = 5000
) -> Dict[str, Any]:
    """Get distribution of move action_ids from valid next-move targets."""
    order = np.lexsort((plies, game_ids))
    sorted_fens = fens[order]
    sorted_gids = game_ids[order]
    sorted_plies = plies[order]

    unique_ids, start_idxs, counts = np.unique(sorted_gids, return_index=True, return_counts=True)

    move_counts = {}
    valid = 0
    invalid = 0

    for gid, start, cnt in zip(unique_ids, start_idxs, counts):
        if cnt < window_len:
            continue
        for w_start in range(0, cnt - window_len + 1, stride):
            if valid + invalid >= max_check:
                break
            last_idx = start + w_start + window_len - 1
            next_idx = start + w_start + window_len

            if next_idx >= start + cnt:
                invalid += 1
                continue
            if last_idx >= len(sorted_fens) or next_idx >= len(sorted_fens):
                invalid += 1
                continue

            fen_from = str(sorted_fens[last_idx])
            fen_to = str(sorted_fens[next_idx])

            try:
                board_from = chess.Board(fen_from)
                board_to = chess.Board(fen_to)
                for move in board_from.legal_moves:
                    board_from.push(move)
                    if board_from.fen() == board_to.fen():
                        action_id = encode_move(move)
                        move_counts[action_id] = move_counts.get(action_id, 0) + 1
                        valid += 1
                        board_from.pop()
                        break
                    board_from.pop()
                else:
                    invalid += 1
            except Exception:
                invalid += 1
        if valid + invalid >= max_check:
            break

    return {
        "checked_windows": valid + invalid,
        "valid_moves": valid,
        "invalid_moves": invalid,
        "valid_pct": (valid / (valid + invalid) * 100) if (valid + invalid) > 0 else 0,
        "unique_moves": len(move_counts),
        "top_moves": dict(sorted(move_counts.items(), key=lambda x: -x[1])[:30]),
    }


def measure_memory_usage(chunk_paths: List[Path], max_chunks: int = 2) -> Dict[str, Any]:
    """Measure actual memory usage when loading chunks."""
    import gc
    import psutil
    import os

    process = psutil.Process(os.getpid())

    gc.collect()
    mem_before = process.memory_info().rss / (1024 * 1024)

    loaded_chunks = []
    for i, path in enumerate(chunk_paths[:max_chunks]):
        data = np.load(path, allow_pickle=False)
        # Force loading all arrays
        _ = data["tensors"]
        _ = data["outcomes"]
        _ = data["white_elos"]
        _ = data["black_elos"]
        _ = data["game_ids"]
        _ = data["plies"]
        if "fens" in data:
            _ = data["fens"]
        loaded_chunks.append(data)

    mem_after = process.memory_info().rss / (1024 * 1024)

    # Get chunk sizes
    chunk_sizes = []
    for path in chunk_paths[:max_chunks]:
        size_mb = path.stat().st_size / (1024 * 1024)
        with np.load(path, allow_pickle=False) as data:
            tensors_shape = data["tensors"].shape
            tensors_dtype = str(data["tensors"].dtype)
        chunk_sizes.append({
            "path": str(path.name),
            "file_size_mb": round(size_mb, 2),
            "tensors_shape": tensors_shape,
            "tensors_dtype": tensors_dtype,
        })

    for data in loaded_chunks:
        data.close()
    gc.collect()
    mem_after_gc = process.memory_info().rss / (1024 * 1024)

    return {
        "chunks_loaded": len(loaded_chunks),
        "mem_before_mb": round(mem_before, 2),
        "mem_after_load_mb": round(mem_after, 2),
        "mem_increase_mb": round(mem_after - mem_before, 2),
        "mem_after_gc_mb": round(mem_after_gc, 2),
        "chunk_details": chunk_sizes,
        "estimated_per_chunk_mb": round((mem_after - mem_before) / len(loaded_chunks), 2) if loaded_chunks else 0,
    }


def audit_chunk(path: Path, window_len: int = 8, stride: int = 1, sample_stride: int = 1) -> Dict[str, Any]:
    """Full audit of a single chunk."""
    print(f"\n{'='*60}")
    print(f"Auditing: {path.name}")
    print(f"{'='*60}")

    with np.load(path, mmap_mode='r', allow_pickle=False) as data:
        info = {
            "path": str(path),
            "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "npz_structure": {
                "files": list(data.files),
                "shapes": {k: data[k].shape for k in data.files},
                "dtypes": {k: str(data[k].dtype) for k in data.files},
            },
        }

        # Verify required fields
        required = {"tensors", "outcomes", "game_ids", "plies", "white_elos", "black_elos", "fens"}
        missing = required - set(data.files)
        info["missing_required_fields"] = list(missing)
        if missing:
            print(f"  WARNING: Missing required fields: {missing}")

        # Extract arrays
        game_ids = data["game_ids"]
        plies = data["plies"]
        outcomes = data["outcomes"]
        fens = data["fens"] if "fens" in data else None

        print(f"  Positions: {len(game_ids)}")
        print(f"  Unique games: {len(np.unique(game_ids))}")
        print(f"  Ply range: {plies.min()} - {plies.max()}")

        # Game ID integrity
        gid_info = verify_game_ids(game_ids)
        info["game_id_integrity"] = gid_info
        print(f"  Game IDs: {gid_info['unique_games']} unique, max positions/game: {gid_info['max_positions_per_game']}")
        if gid_info["truncation_suspects"]:
            print(f"  WARNING: {len(gid_info['truncation_suspects'])} truncation suspects")

        # Ply ordering
        ply_info = verify_ply_ordering(game_ids, plies)
        info["ply_ordering"] = ply_info
        print(f"  Ply ordering: {'CORRECT' if ply_info['is_correctly_ordered'] else 'ISSUES FOUND'}")
        if ply_info["ply_gap_issues"]:
            print(f"  WARNING: {len(ply_info['ply_gap_issues'])} ply gap issues")

        # Outcome distribution
        outcome_info = verify_outcome_distribution(outcomes)
        info["outcome_distribution"] = outcome_info
        print(f"  Outcome dist: {outcome_info['distribution']}")

        # FEN verification
        if fens is not None:
            fen_info = verify_fens(fens)
            info["fen_validity"] = fen_info
            print(f"  FEN validity: {fen_info['invalid_count']}/{fen_info['checked']} invalid")

            # Next-move targets
            move_info = verify_next_move_targets(fens, game_ids, plies, window_len, stride)
            info["next_move_targets"] = move_info
            print(f"  Next-move: {move_info['valid_next_moves']}/{move_info['total_windows_checked']} valid ({move_info['valid_pct']:.1f}%)")
            print(f"  Boundary crossings: {move_info['game_boundary_crossings']}")

            # Sample stride compatibility
            stride_info = verify_sample_stride_compatibility(fens, game_ids, plies, sample_stride, window_len, stride)
            info["sample_stride_compatibility"] = stride_info
            print(f"  Stride compatibility: {stride_info['compatibility_pct']:.1f}% compatible")

            # Move label distribution
            move_dist = verify_move_label_distribution(fens, game_ids, plies, window_len, stride)
            info["move_label_distribution"] = move_dist
            print(f"  Move labels: {move_dist['valid_moves']}/{move_dist['checked_windows']} valid, {move_dist['unique_moves']} unique moves")
        else:
            print("  No FEN data available")
            info["fen_validity"] = {"error": "No FEN data in NPZ"}

    return info


def main():
    parser = argparse.ArgumentParser(description="Audit real chess NPZ data chunks")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing processed NPZ chunks")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"], help="Split to audit")
    parser.add_argument("--max-chunks", type=int, default=3, help="Maximum chunks to audit in detail")
    parser.add_argument("--window-len", type=int, default=8, help="Window length used in training")
    parser.add_argument("--stride", type=int, default=1, help="Stride used in training")
    parser.add_argument("--sample-stride", type=int, default=1, help="Sample stride used in build_dataset")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for results")
    parser.add_argument("--measure-memory", action="store_true", help="Measure actual RAM usage")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"ERROR: Data directory not found: {data_dir}")
        sys.exit(1)

    # Discover chunks
    chunks = []
    for pattern in [f"**/{args.split}_positions.npz", f"{args.split}_positions.npz"]:
        found = list(data_dir.glob(pattern))
        if found:
            chunks.extend(found)
    chunks = sorted(set(chunks))

    if not chunks:
        print(f"ERROR: No {args.split} chunks found in {data_dir}")
        print("Expected structure: data_dir/batch_*/chunk_*/{split}_positions.npz or data_dir/{split}_positions.npz")
        sys.exit(1)

    print(f"Found {len(chunks)} {args.split} chunks")
    print(f"Will audit first {min(args.max_chunks, len(chunks))} in detail")

    # Audit summary for all chunks (lightweight)
    all_chunks_summary = []
    for path in chunks:
        info = load_npz_info(path)
        all_chunks_summary.append({
            "path": str(path),
            "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "num_positions": info["shape"].get("tensors", [0])[0],
            "has_fens": "fens" in info["files"],
            "missing_fields": list({"tensors", "outcomes", "game_ids", "plies", "white_elos", "black_elos", "fens"} - set(info["files"])),
        })

    # Detailed audit for first N chunks
    detailed_results = []
    for path in chunks[:args.max_chunks]:
        try:
            result = audit_chunk(path, args.window_len, args.stride, args.sample_stride)
            detailed_results.append(result)
        except Exception as e:
            print(f"  ERROR auditing {path}: {e}")
            detailed_results.append({"path": str(path), "error": str(e)})

    # Memory measurement
    memory_info = None
    if args.measure_memory:
        print(f"\n{'='*60}")
        print("Measuring memory usage...")
        print(f"{'='*60}")
        memory_info = measure_memory_usage(chunks, min(args.max_chunks, len(chunks)))
        print(f"  Memory increase: {memory_info['mem_increase_mb']:.1f} MB for {memory_info['chunks_loaded']} chunks")
        print(f"  Est. per chunk: {memory_info['estimated_per_chunk_mb']:.1f} MB")

    # Compile full report
    report = {
        "audit_config": {
            "data_dir": str(data_dir),
            "split": args.split,
            "window_len": args.window_len,
            "stride": args.stride,
            "sample_stride": args.sample_stride,
            "max_chunks_detailed": args.max_chunks,
        },
        "chunks_found": len(chunks),
        "all_chunks_summary": all_chunks_summary,
        "detailed_audits": detailed_results,
        "memory_measurement": memory_info,
    }

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total {args.split} chunks: {len(chunks)}")
    total_positions = sum(c["num_positions"] for c in all_chunks_summary)
    print(f"Total positions: {total_positions}")
    chunks_with_fens = sum(1 for c in all_chunks_summary if c["has_fens"])
    print(f"Chunks with FENs: {chunks_with_fens}/{len(chunks)}")
    chunks_missing = sum(1 for c in all_chunks_summary if c["missing_fields"])
    if chunks_missing:
        print(f"WARNING: {chunks_missing} chunks missing required fields")

    if detailed_results:
        valid_moves_total = sum(r.get("next_move_targets", {}).get("valid_next_moves", 0) for r in detailed_results)
        total_checked = sum(r.get("next_move_targets", {}).get("total_windows_checked", 0) for r in detailed_results)
        if total_checked > 0:
            print(f"Next-move validity: {valid_moves_total}/{total_checked} ({valid_moves_total/total_checked*100:.1f}%)")

    # Save output
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nFull report saved to: {args.output}")
    else:
        # Print as JSON to stdout
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()