"""Tests for legal-move inference in SequenceOutcomeModel.predict_next_move.

Module under test: src/models/sequence_outcome.py (predict_next_move) and
src/data/board_encoder.py (encode/decode roundtrip). No existing test file
covered these; user instruction: "Add CPU tests for legal move filtering and
probability behavior."
"""

import numpy as np
import torch
import chess

from src.models.sequence_outcome import SequenceOutcomeModel
from src.data.board_encoder import board_to_tensor, encode_move, decode_move, NUM_MOVE_ACTIONS


def _make_window(board: chess.Board, seq_len: int = 4) -> torch.Tensor:
    planes = np.stack([board_to_tensor(board) for _ in range(seq_len)])
    return torch.from_numpy(planes).unsqueeze(0).float()  # (1, S, 8, 8, 18)


def test_encode_decode_roundtrip():
    """Known moves encode and decode reversibly, including promotions."""
    board = chess.Board()
    for move in board.legal_moves:
        assert decode_move(encode_move(move), chess.WHITE) == move

    # White promotion from a7
    for promo_char in ['q', 'n', 'b', 'r']:
        move = chess.Move.from_uci(f"a7a8{promo_char}")
        assert decode_move(encode_move(move), chess.WHITE) == move

    # Black promotion from a2
    for promo_char in ['q', 'n', 'b', 'r']:
        move = chess.Move.from_uci(f"a2a1{promo_char}")
        assert decode_move(encode_move(move), chess.BLACK) == move


def test_predict_next_move_returns_only_legal_moves():
    model = SequenceOutcomeModel()
    model.eval()

    board = chess.Board()
    positions = _make_window(board)
    current_board = chess.Board(board.fen())

    results = model.predict_next_move(
        positions, torch.tensor([1500.0]), torch.tensor([1500.0]), current_board, top_k=3
    )

    assert len(results) == 1
    for move, prob in results[0]:
        assert move in current_board.legal_moves
        assert 0.0 <= prob <= 1.0
    assert len(results[0]) <= 3


def test_predict_next_move_ranked_by_probability():
    model = SequenceOutcomeModel()
    model.eval()

    board = chess.Board()
    results = model.predict_next_move(
        _make_window(board), torch.tensor([1500.0]), torch.tensor([1500.0]),
        chess.Board(board.fen()), top_k=5
    )

    probs = [prob for _, prob in results[0]]
    assert probs == sorted(probs, reverse=True)


def test_predict_next_move_black_turn():
    """Legal-move filtering respects side to move (decode_move turn argument)."""
    model = SequenceOutcomeModel()
    model.eval()

    board = chess.Board('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1')
    results = model.predict_next_move(
        _make_window(board), torch.tensor([1500.0]), torch.tensor([1500.0]),
        chess.Board(board.fen()), top_k=5
    )

    for move, prob in results[0]:
        assert move in chess.Board(board.fen()).legal_moves


def test_predict_next_move_fallback_finds_legal_move():
    """Even with top_k=1, fallback guarantees at least one legal move."""
    model = SequenceOutcomeModel()
    model.eval()

    board = chess.Board()
    results = model.predict_next_move(
        _make_window(board), torch.tensor([1500.0]), torch.tensor([1500.0]),
        chess.Board(board.fen()), top_k=1
    )

    assert len(results[0]) >= 1
    assert results[0][0][0] in chess.Board(board.fen()).legal_moves


def test_decode_move_rejects_out_of_range():
    for bad in (-1, NUM_MOVE_ACTIONS, NUM_MOVE_ACTIONS + 100):
        try:
            decode_move(bad)
            assert False, f"decode_move({bad}) should have raised"
        except ValueError:
            pass


if __name__ == "__main__":
    test_encode_decode_roundtrip()
    test_predict_next_move_returns_only_legal_moves()
    test_predict_next_move_ranked_by_probability()
    test_predict_next_move_black_turn()
    test_predict_next_move_fallback_finds_legal_move()
    test_decode_move_rejects_out_of_range()
    print("All legal-move inference tests passed")
