"""
board_encoder.py
================
Encodes a python-chess Board into an 8x8x18 uint8 NumPy tensor for machine learning models,
and provides promotion-aware move encoding/decoding.

Tensor Planes (Shape: 8, 8, 18, dtype=np.uint8):
- Channels 0-5: White pieces (Pawn, Knight, Bishop, Rook, Queen, King)
- Channels 6-11: Black pieces (Pawn, Knight, Bishop, Rook, Queen, King)
- Channel 12: Side to move (all 1s if White, all 0s if Black)
- Channel 13: White Kingside castling rights (all 1s if available, else 0s)
- Channel 14: White Queenside castling rights (all 1s if available, else 0s)
- Channel 15: Black Kingside castling rights (all 1s if available, else 0s)
- Channel 16: Black Queenside castling rights (all 1s if available, else 0s)
- Channel 17: En-passant target square (1 at target square row/col if available, else 0s)

Promotion-Aware Move Encoding:
Standard moves (no promotion):
  base_id = from_square * 64 + to_square (range 0 .. 4095)
Promotions:
  Pawn promotions occur only from rank 7 to rank 8 (White) or rank 2 to rank 1 (Black).
  There are 8 files * 3 possible target directions (capture left, push straight, capture right) = 24 moves per color.
  To guarantee that every promotion piece choice (Queen, Knight, Bishop, Rook) has a strictly unique,
  non-overlapping action ID that NEVER collides with standard non-promotion moves:
  - 4096 .. 4119 (24 moves): Queen promotions
  - 4120 .. 4143 (24 moves): Knight promotions
  - 4144 .. 4167 (24 moves): Bishop promotions
  - 4168 .. 4191 (24 moves): Rook promotions
  Total discrete move actions: 4096 + (4 * 24) = 4192.
  Every valid chess move (including all 4 promotion choices) maps reversibly 1-to-1 without collision.
"""

from __future__ import annotations

from typing import Optional
import chess
import numpy as np

# Total number of discrete promotion-aware action classes:
# 4096 base moves + 96 promotion moves (24 directions * 4 promotion pieces)
NUM_MOVE_ACTIONS = 4192

# Mapping piece symbols to channels
PIECE_TYPE_MAP = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}

PROMOTION_PIECES = [chess.QUEEN, chess.KNIGHT, chess.BISHOP, chess.ROOK]


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """
    Convert a chess.Board into an 8x8x18 uint8 numpy tensor.

    Rows: Rank 8 (row 0) to Rank 1 (row 7).
    Cols: File A (col 0) to File H (col 7).
    """
    tensor = np.zeros((8, 8, 18), dtype=np.uint8)

    # Channels 0-11: Pieces
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            # Map chess square (0..63) to 8x8 row/col
            # chess.square_rank: 0 is rank 1, 7 is rank 8
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            channel_offset = 0 if piece.color == chess.WHITE else 6
            piece_idx = PIECE_TYPE_MAP[piece.piece_type]
            tensor[row, col, channel_offset + piece_idx] = 1

    # Channel 12: Side to move
    if board.turn == chess.WHITE:
        tensor[:, :, 12] = 1

    # Channels 13-16: Castling rights
    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[:, :, 13] = 1
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[:, :, 14] = 1
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[:, :, 15] = 1
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[:, :, 16] = 1

    # Channel 17: En-passant target square
    if board.ep_square is not None:
        ep_row = 7 - chess.square_rank(board.ep_square)
        ep_col = chess.square_file(board.ep_square)
        tensor[ep_row, ep_col, 17] = 1

    return tensor


def encode_move(move: chess.Move) -> int:
    """
    Encode a chess.Move into a unique discrete integer action ID in [0, 4192).
    Standard moves without promotion map to from_square * 64 + to_square (0..4095).
    Promotions (Queen, Knight, Bishop, Rook) map to dedicated non-overlapping slots in 4096..4191.
    """
    from_sq = move.from_square
    to_sq = move.to_square
    promo = move.promotion

    if promo is None:
        return from_sq * 64 + to_sq

    if promo not in PROMOTION_PIECES:
        raise ValueError(f"Invalid promotion piece: {promo} in move {move.uci()}")

    from_file = chess.square_file(from_sq)
    to_file = chess.square_file(to_sq)
    from_rank = chess.square_rank(from_sq)
    to_rank = chess.square_rank(to_sq)

    # Validate that this is indeed a valid promotion rank transition
    is_white_promo = (from_rank == 6 and to_rank == 7)
    is_black_promo = (from_rank == 1 and to_rank == 0)
    if not (is_white_promo or is_black_promo):
        raise ValueError(f"Move {move.uci()} specifies promotion but rank transition is invalid: rank {from_rank}->{to_rank}")

    # Direction: 0 (push straight), 1 (capture left, file - 1), 2 (capture right, file + 1)
    file_diff = to_file - from_file
    if file_diff == 0:
        dir_offset = 0
    elif file_diff == -1:
        dir_offset = 1
    elif file_diff == 1:
        dir_offset = 2
    else:
        raise ValueError(f"Invalid promotion move file distance: {move.uci()}")

    promo_idx = PROMOTION_PIECES.index(promo)
    # 24 moves per promotion piece: from_file (0..7) * 3 + dir_offset (0..2)
    slot = from_file * 3 + dir_offset
    return 4096 + (promo_idx * 24) + slot


def decode_move(action_id: int, turn: chess.Color = chess.WHITE) -> chess.Move:
    """
    Decode an action ID in [0, 4192) back into a chess.Move object.
    Requires the active player's turn to resolve promotion ranks.
    """
    if not (0 <= action_id < NUM_MOVE_ACTIONS):
        raise ValueError(f"Action ID {action_id} out of bounds [0, {NUM_MOVE_ACTIONS})")

    if action_id < 4096:
        from_sq = action_id // 64
        to_sq = action_id % 64
        return chess.Move(from_sq, to_sq)

    # Promotion move (Queen, Knight, Bishop, Rook)
    offset = action_id - 4096
    promo_idx = offset // 24
    slot = offset % 24

    promo = PROMOTION_PIECES[promo_idx]
    from_file = slot // 3
    dir_offset = slot % 3

    if dir_offset == 0:
        to_file = from_file
    elif dir_offset == 1:
        to_file = from_file - 1
    elif dir_offset == 2:
        to_file = from_file + 1
    else:
        raise ValueError(f"Invalid dir_offset: {dir_offset}")

    # Check bounds of resulting file
    if not (0 <= to_file <= 7):
        raise ValueError(f"Decoded move has invalid target file {to_file} for action_id {action_id}")

    if turn == chess.WHITE:
        from_sq = chess.square(from_file, 6)
        to_sq = chess.square(to_file, 7)
    else:
        from_sq = chess.square(from_file, 1)
        to_sq = chess.square(to_file, 0)

    return chess.Move(from_sq, to_sq, promotion=promo)
