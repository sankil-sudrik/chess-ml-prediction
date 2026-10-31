"""
Tests for board_encoder.py:
- Tensor shape (8, 8, 18) and dtype (uint8).
- Piece plane mappings for White and Black.
- Side to move channel (channel 12).
- Castling rights channels (channels 13-16).
- En-passant target square encoding (channel 17).
- Move encode/decode reversibility, exhaustive promotion testing across all 4 pieces (Queen, Knight, Bishop, Rook).
- Collision-free checks between standard moves and promotion moves.
- Out of bounds and invalid move error handling.
"""

import unittest
import chess
import numpy as np

from src.data.board_encoder import (
    board_to_tensor,
    encode_move,
    decode_move,
    NUM_MOVE_ACTIONS,
    PROMOTION_PIECES,
)


class TestBoardEncoder(unittest.TestCase):
    def test_tensor_shape_and_dtype(self):
        board = chess.Board()
        tensor = board_to_tensor(board)
        self.assertEqual(tensor.shape, (8, 8, 18))
        self.assertEqual(tensor.dtype, np.uint8)

    def test_starting_position_planes(self):
        board = chess.Board()
        tensor = board_to_tensor(board)

        # White Pawns (channel 0) on rank 2 (row 6)
        self.assertEqual(tensor[6, :, 0].sum(), 8)
        # Black Pawns (channel 6) on rank 7 (row 1)
        self.assertEqual(tensor[1, :, 6].sum(), 8)

        # White King (channel 5) on e1 (row 7, col 4)
        self.assertEqual(tensor[7, 4, 5], 1)
        # Black King (channel 11) on e8 (row 0, col 4)
        self.assertEqual(tensor[0, 4, 11], 1)

        # Side to move: White to move -> Channel 12 is all 1s
        self.assertEqual(tensor[:, :, 12].sum(), 64)

        # Castling rights: All available at start -> Channels 13-16 are all 1s
        for c in range(13, 17):
            self.assertEqual(tensor[:, :, c].sum(), 64)

        # En-passant: None at start -> Channel 17 is all 0s
        self.assertEqual(tensor[:, :, 17].sum(), 0)

    def test_side_to_move_black(self):
        board = chess.Board()
        board.push_san("e4")
        tensor = board_to_tensor(board)
        # Now Black to move -> Channel 12 is all 0s
        self.assertEqual(tensor[:, :, 12].sum(), 0)

    def test_castling_rights_cleared(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        tensor = board_to_tensor(board)
        # All castling rights present
        for c in range(13, 17):
            self.assertEqual(tensor[:, :, c].sum(), 64)

        # White king moves -> White loses castling rights
        board.push_san("Ke2")
        tensor_after = board_to_tensor(board)
        self.assertEqual(tensor_after[:, :, 13].sum(), 0)
        self.assertEqual(tensor_after[:, :, 14].sum(), 0)
        # Black castling rights intact
        self.assertEqual(tensor_after[:, :, 15].sum(), 64)
        self.assertEqual(tensor_after[:, :, 16].sum(), 64)

    def test_en_passant_target_square(self):
        board = chess.Board()
        board.push_san("e4")  # ep square is e3 (rank 3, file e -> row 5, col 4)
        tensor = board_to_tensor(board)
        self.assertEqual(tensor[:, :, 17].sum(), 1)
        self.assertEqual(tensor[5, 4, 17], 1)

    def test_standard_move_encoding(self):
        # e2e4: e2=12, e4=28 -> 12 * 64 + 28 = 796
        move = chess.Move.from_uci("e2e4")
        action_id = encode_move(move)
        self.assertEqual(action_id, 12 * 64 + 28)
        decoded = decode_move(action_id, turn=chess.WHITE)
        self.assertEqual(decoded.from_square, move.from_square)
        self.assertEqual(decoded.to_square, move.to_square)
        self.assertIsNone(decoded.promotion)

    def test_exhaustive_promotion_reversibility(self):
        """
        Exhaustively test all valid pawn promotion directions (straight, capture left, capture right)
        across all 8 files and all 4 promotion targets (Queen, Knight, Bishop, Rook)
        for both White and Black.
        Verify:
        1. Every promotion move maps into [4096, 4192).
        2. No promotion ID collides with any other promotion ID.
        3. No promotion ID collides with standard move IDs (< 4096).
        4. Every move decodes reversibly back to the exact chess.Move.
        """
        seen_action_ids = set()

        for turn in (chess.WHITE, chess.BLACK):
            from_rank = 6 if turn == chess.WHITE else 1
            to_rank = 7 if turn == chess.WHITE else 0

            for from_file in range(8):
                # Directions: straight (0), capture left (-1), capture right (+1)
                for dir_offset in (0, -1, 1):
                    to_file = from_file + dir_offset
                    if not (0 <= to_file <= 7):
                        continue

                    from_sq = chess.square(from_file, from_rank)
                    to_sq = chess.square(to_file, to_rank)

                    for promo_piece in PROMOTION_PIECES:
                        move = chess.Move(from_sq, to_sq, promotion=promo_piece)
                        action_id = encode_move(move)

                        # Must be within promotions range
                        self.assertTrue(4096 <= action_id < NUM_MOVE_ACTIONS)

                        # Check decode reversibility
                        decoded = decode_move(action_id, turn=turn)
                        self.assertEqual(decoded, move)
                        self.assertEqual(decoded.promotion, promo_piece)

                        # Re-verify unique action ID per promotion choice for each color
                        # Note: action IDs for identical file geometry share identical action space
                        seen_action_ids.add((action_id, decoded.promotion))

        # 8 files * 3 directions minus edges (2 corners miss 1 capture direction = 22 valid paths)
        # 22 valid geometric promotion paths * 4 piece choices = 88 valid distinct actions
        self.assertEqual(len(seen_action_ids), 88)

    def test_promotion_vs_standard_move_non_collision(self):
        """Ensure standard pawn pushes and queen promotions never collide."""
        # e7e8 as normal move (invalid in chess without promo, but as a test of base encoding)
        base_move = chess.Move(chess.E7, chess.E8)
        base_id = encode_move(base_move)
        self.assertLess(base_id, 4096)

        # e7e8q is a promotion move
        promo_move = chess.Move(chess.E7, chess.E8, promotion=chess.QUEEN)
        promo_id = encode_move(promo_move)
        self.assertGreaterEqual(promo_id, 4096)
        self.assertNotEqual(base_id, promo_id)

    def test_invalid_action_id_handling(self):
        with self.assertRaises(ValueError):
            decode_move(-1)
        with self.assertRaises(ValueError):
            decode_move(NUM_MOVE_ACTIONS)
        with self.assertRaises(ValueError):
            decode_move(99999)


if __name__ == "__main__":
    unittest.main()
