"""
test_fast_move_equivalence.py
=============================
Equivalence and speed tests for fast move derivation.

Requirements:
- On 20,000+ consecutive position pairs from random legal games, new function
  returns exactly the same action_id as the current function for every pair,
  including -1 cases. Must include castling, en passant, and promotion pairs.
- New must be at least 3x faster than old.
"""

import time
import chess
import numpy as np

from src.data.board_encoder import board_to_tensor, encode_move, NUM_MOVE_ACTIONS
from src.models.sequence_dataset import _derive_move_label_from_chunk
from src.models.fast_move_derivation import (
    derive_move_fast,
    derive_move_fast_from_fens,
    derive_move_from_chunk_fast,
)


# Preserve the old slow implementation for benchmarking
def _derive_move_label_from_chunk_OLD(chunk_data: dict, window_start_idx: int, window_len: int = 1) -> int:
    """OLD slow implementation - iterates all legal moves."""
    import chess
    try:
        if "fens" not in chunk_data:
            return -1
        fens = chunk_data["fens"]
        last_idx = window_start_idx + window_len - 1
        next_idx = window_start_idx + window_len

        if next_idx >= len(fens) or last_idx >= len(fens):
            return -1

        fen_from = str(fens[last_idx])
        fen_to = str(fens[next_idx])

        board_from = chess.Board(fen_from)
        board_to = chess.Board(fen_to)

        for move in board_from.legal_moves:
            board_from.push(move)
            if board_from.fen() == board_to.fen():
                board_from.pop()
                from src.data.board_encoder import encode_move
                return encode_move(move)
            board_from.pop()

        return -1
    except Exception:
        return -1


def generate_random_game() -> list:
    """Generate a random legal game and return list of (board, fen) pairs."""
    board = chess.Board()
    positions = []

    while not board.is_game_over():
        positions.append((board.copy(), board.fen()))
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            break
        move = np.random.choice(legal_moves)
        board.push(move)

    # Add final position
    positions.append((board.copy(), board.fen()))
    return positions


def test_equivalence_on_random_games(num_pairs: int = 20000):
    """Test that fast derivation matches old derivation on random legal games."""
    print(f"Generating {num_pairs} position pairs from random legal games...")

    # Generate enough games to get the required number of pairs
    all_pairs = []
    while len(all_pairs) < num_pairs:
        game_positions = generate_random_game()
        for i in range(len(game_positions) - 1):
            if len(all_pairs) >= num_pairs:
                break
            fen_from = game_positions[i][1]
            fen_to = game_positions[i + 1][1]
            all_pairs.append((fen_from, fen_to))

    print(f"Testing equivalence on {len(all_pairs)} pairs...")

    mismatches = 0
    mismatch_details = []
    old_returns = []
    new_returns = []

    for i, (fen_from, fen_to) in enumerate(all_pairs):
        if i % 2000 == 0:
            print(f"  Progress: {i}/{len(all_pairs)}")

        # Old method
        chunk_data = {"fens": np.array([fen_from, fen_to], dtype=object)}
        old_result = _derive_move_label_from_chunk(chunk_data, 0, window_len=1)

        # New method
        new_result = derive_move_fast_from_fens(fen_from, fen_to)

        old_returns.append(old_result)
        new_returns.append(new_result)

        if old_result != new_result:
            mismatches += 1
            if len(mismatch_details) < 10:
                board_from = chess.Board(fen_from)
                board_to = chess.Board(fen_to)
                move_played = None
                for move in board_from.legal_moves:
                    board_from.push(move)
                    if board_from.fen() == board_to.fen():
                        move_played = move.uci()
                    board_from.pop()
                mismatch_details.append({
                    "fen_from": fen_from,
                    "fen_to": fen_to,
                    "move_played": move_played,
                    "old": old_result,
                    "new": new_result,
                })

    print(f"\nEquivalence Results:")
    print(f"  Total pairs: {len(all_pairs)}")
    print(f"  Matches: {len(all_pairs) - mismatches}")
    print(f"  Mismatches: {mismatches}")

    if mismatches > 0:
        print(f"\nFirst {len(mismatch_details)} mismatches:")
        for m in mismatch_details:
            print(f"  Move: {m['move_played']}")
            print(f"    Old: {m['old']}, New: {m['new']}")
            print(f"    FEN from: {m['fen_from']}")
            print(f"    FEN to:   {m['fen_to']}")

    return mismatches == 0, mismatches, mismatch_details


def test_specific_cases():
    """Test specific edge cases: castling, en passant, promotions."""
    print("\nTesting specific edge cases...")

    test_cases = []

    # Castling cases
    # White KS
    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    board.push_san("e4")
    board.push_san("e5")
    board.push_san("Nf3")
    board.push_san("Nc6")
    board.push_san("Bc4")
    board.push_san("Bc5")
    board.push_san("O-O")
    fen_from = board.fen()
    # Need position before O-O
    board.pop()
    fen_before = board.fen()
    test_cases.append(("White KS castling", fen_before, fen_from))

    # White QS
    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    board.push_san("e4")
    board.push_san("e5")
    board.push_san("Nf3")
    board.push_san("Nc6")
    board.push_san("Bb5")
    board.push_san("a6")
    board.push_san("Ba4")
    board.push_san("Nf6")
    board.push_san("O-O")
    board.push_san("Be7")
    board.push_san("Re1")
    board.push_san("b5")
    board.push_san("Bb3")
    board.push_san("O-O")
    fen_from = board.fen()
    board.pop()
    fen_before = board.fen()
    test_cases.append(("White QS castling", fen_before, fen_from))

    # En passant - proper setup
    board = chess.Board()
    board.push_san("e4")  # white
    board.push_san("d5")  # black
    board.push_san("exd5")  # white captures - now white pawn on d5
    board.push_san("e5")  # black moves e7-e5 (two squares), creates en passant on e6
    fen_before = board.fen()  # White to move, can capture en passant on e6
    board.push_san("dxe6")  # white captures en passant
    fen_after = board.fen()
    test_cases.append(("En passant", fen_before, fen_after))

    # White promotion to Queen
    board = chess.Board("8/P7/8/8/8/8/8/8 w - - 0 1")
    board.push_san("a8=Q")
    fen_from = board.fen()
    board.pop()
    fen_before = board.fen()
    test_cases.append(("White promotion to Queen", fen_before, fen_from))

    # White promotion to Knight
    board = chess.Board("8/P7/8/8/8/8/8/8 w - - 0 1")
    board.push_san("a8=N")
    fen_from = board.fen()
    board.pop()
    fen_before = board.fen()
    test_cases.append(("White promotion to Knight", fen_before, fen_from))

    # Black promotion
    board = chess.Board("8/8/8/8/8/8/p7/8 b - - 0 1")
    board.push_san("a1=Q")
    fen_from = board.fen()
    board.pop()
    fen_before = board.fen()
    test_cases.append(("Black promotion to Queen", fen_before, fen_from))

    # Promotion with capture: white pawn on a7, black piece on b8
    board = chess.Board("1p6/P7/8/8/8/8/8/8 w - - 0 1")
    board.push_uci("a7b8q")
    fen_from = board.fen()
    board.pop()
    fen_before = board.fen()
    test_cases.append(("Promotion with capture", fen_before, fen_from))

    print(f"\nTesting {len(test_cases)} specific cases:")
    all_pass = True
    for name, fen_from, fen_to in test_cases:
        chunk_data = {"fens": np.array([fen_from, fen_to], dtype=object)}
        old_result = _derive_move_label_from_chunk(chunk_data, 0, window_len=1)
        new_result = derive_move_fast_from_fens(fen_from, fen_to)

        board_from = chess.Board(fen_from)
        move_played = None
        for move in board_from.legal_moves:
            board_from.push(move)
            if board_from.fen() == fen_to:
                move_played = move.uci()
            board_from.pop()

        status = "PASS" if old_result == new_result else "FAIL"
        if old_result != new_result:
            all_pass = False
        print(f"  {status}: {name} - Move: {move_played}, Old: {old_result}, New: {new_result}")

    return all_pass


def benchmark_speed(num_iterations: int = 10000):
    """Benchmark old vs new derivation speed."""
    print(f"\nBenchmarking speed on {num_iterations} iterations...")

    # Generate test positions
    board = chess.Board()
    test_pairs = []
    for _ in range(num_iterations):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            board = chess.Board()
            legal_moves = list(board.legal_moves)
        move = np.random.choice(legal_moves)
        fen_from = board.fen()
        board.push(move)
        fen_to = board.fen()
        board.pop()
        test_pairs.append((fen_from, fen_to))

    # Warm up
    for fen_from, fen_to in test_pairs[:100]:
        _derive_move_label_from_chunk_OLD({"fens": np.array([fen_from, fen_to], dtype=object)}, 0, 1)
        derive_move_fast_from_fens(fen_from, fen_to)

    # Benchmark old
    start = time.perf_counter()
    for fen_from, fen_to in test_pairs:
        _derive_move_label_from_chunk_OLD({"fens": np.array([fen_from, fen_to], dtype=object)}, 0, 1)
    old_time = time.perf_counter() - start

    # Benchmark new
    start = time.perf_counter()
    for fen_from, fen_to in test_pairs:
        derive_move_fast_from_fens(fen_from, fen_to)
    new_time = time.perf_counter() - start

    old_per_sample = (old_time / num_iterations) * 1000
    new_per_sample = (new_time / num_iterations) * 1000
    speedup = old_time / new_time if new_time > 0 else float('inf')

    print(f"\nSpeed Benchmark Results:")
    print(f"  Old method: {old_time:.3f}s total, {old_per_sample:.3f} ms/sample")
    print(f"  New method: {new_time:.3f}s total, {new_per_sample:.3f} ms/sample")
    print(f"  Speedup: {speedup:.2f}x")

    return speedup >= 3.0, speedup, old_per_sample, new_per_sample


def test_tensor_level_equivalence(num_pairs: int = 10000):
    """Test equivalence at tensor level (used by dataset)."""
    print(f"\nTesting tensor-level equivalence on {num_pairs} pairs...")

    # Generate random game positions as tensors
    test_pairs = []
    while len(test_pairs) < num_pairs:
        board = chess.Board()
        moves_made = 0
        while not board.is_game_over() and moves_made < 50:
            tensor_from = board_to_tensor(board)
            legal_moves = list(board.legal_moves)
            move = np.random.choice(legal_moves)
            board.push(move)
            tensor_to = board_to_tensor(board)
            test_pairs.append((tensor_from, tensor_to, encode_move(move)))
            moves_made += 1
        if len(test_pairs) >= num_pairs:
            break

    mismatches = 0
    for i, (tensor_from, tensor_to, expected) in enumerate(test_pairs):
        if i % 2000 == 0:
            print(f"  Progress: {i}/{len(test_pairs)}")

        new_result = derive_move_fast(tensor_from, tensor_to)
        if new_result != expected:
            mismatches += 1
            if mismatches <= 5:
                print(f"  Mismatch: expected {expected}, got {new_result}")

    print(f"  Tensor-level: {len(test_pairs) - mismatches}/{len(test_pairs)} match")
    return mismatches == 0


if __name__ == "__main__":
    print("=" * 60)
    print("FAST MOVE DERIVATION - EQUIVALENCE & SPEED TESTS")
    print("=" * 60)

    # Test specific cases first
    specific_pass = test_specific_cases()

    # Test on random games (20,000 pairs)
    equiv_pass, mismatches, _ = test_equivalence_on_random_games(20000)

    # Test tensor level
    tensor_pass = test_tensor_level_equivalence(10000)

    # Benchmark speed
    speed_pass, speedup, old_ms, new_ms = benchmark_speed(10000)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Specific edge cases: {'PASS' if specific_pass else 'FAIL'}")
    print(f"Random games (20k):  {'PASS' if equiv_pass else 'FAIL'} ({mismatches} mismatches)")
    print(f"Tensor level (10k):  {'PASS' if tensor_pass else 'FAIL'}")
    print(f"Speed (3x target):   {'PASS' if speed_pass else 'FAIL'} ({speedup:.2f}x speedup)")
    print(f"  Old: {old_ms:.3f} ms/sample, New: {new_ms:.3f} ms/sample")

    all_pass = specific_pass and equiv_pass and tensor_pass and speed_pass
    print(f"\nOVERALL: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")