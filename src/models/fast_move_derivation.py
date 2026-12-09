"""
fast_move_derivation.py
=======================
Fast move derivation from consecutive board tensors (8x8x18 uint8).

Instead of iterating all legal moves (~35 avg) with push/fen/pop (~0.85ms),
this compares tensor planes directly to find the changed squares.

Target: 3x+ speedup with identical action_id labels to _derive_move_label_from_chunk.
"""

import chess
import numpy as np

from src.data.board_encoder import encode_move, PIECE_TYPE_MAP, PROMOTION_PIECES


# Channel indices in the 8x8x18 tensor
WHITE_PAWN, WHITE_KNIGHT, WHITE_BISHOP, WHITE_ROOK, WHITE_QUEEN, WHITE_KING = range(6)
BLACK_PAWN, BLACK_KNIGHT, BLACK_BISHOP, BLACK_ROOK, BLACK_QUEEN, BLACK_KING = range(6, 12)
SIDE_TO_MOVE = 12
WHITE_KS, WHITE_QS, BLACK_KS, BLACK_QS = 13, 14, 15, 16
EN_PASSANT = 17


def _tensor_to_board(tensor: np.ndarray) -> chess.Board:
    """Convert 8x8x18 tensor back to python-chess Board for validation.
    Only used for debugging/equivalence checking."""
    board = chess.Board()
    board.clear()

    for square in chess.SQUARES:
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        for pt_idx, piece_type in enumerate([chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]):
            if tensor[row, col, pt_idx]:
                board.set_piece_at(square, chess.Piece(piece_type, chess.WHITE))
                break
            if tensor[row, col, pt_idx + 6]:
                board.set_piece_at(square, chess.Piece(piece_type, chess.BLACK))
                break

    board.turn = chess.WHITE if tensor[0, 0, SIDE_TO_MOVE] else chess.BLACK

    if tensor[0, 0, WHITE_KS]:
        board.castling_rights |= chess.BB_H1
    if tensor[0, 0, WHITE_QS]:
        board.castling_rights |= chess.BB_A1
    if tensor[0, 0, BLACK_KS]:
        board.castling_rights |= chess.BB_H8
    if tensor[0, 0, BLACK_QS]:
        board.castling_rights |= chess.BB_A8

    ep_sq = np.where(tensor[:, :, EN_PASSANT])
    if len(ep_sq[0]) > 0:
        row, col = ep_sq[0][0], ep_sq[1][0]
        board.ep_square = chess.square(col, 7 - row)

    return board


def _find_changed_squares(tensor_from: np.ndarray, tensor_to: np.ndarray) -> tuple:
    """
    Find squares where pieces changed between two tensors.
    Returns (from_squares, to_squares, changed_channels_from, changed_channels_to)
    Ignores channel 12 (side to move) as it changes globally when turn changes.
    """
    diff = tensor_from != tensor_to
    changed = np.where(diff)
    if len(changed[0]) == 0:
        return [], [], [], []

    rows, cols, channels = changed

    from_squares = []
    to_squares = []
    from_channels = []
    to_channels = []

    for r, c, ch in zip(rows, cols, channels):
        # Ignore side-to-move channel (12) - it flips for all squares on turn change
        if ch == SIDE_TO_MOVE:
            continue
        square = chess.square(c, 7 - r)
        if tensor_from[r, c, ch] and not tensor_to[r, c, ch]:
            from_squares.append(square)
            from_channels.append(ch)
        elif not tensor_from[r, c, ch] and tensor_to[r, c, ch]:
            to_squares.append(square)
            to_channels.append(ch)

    return from_squares, to_squares, from_channels, to_channels


def _piece_from_channel(channel: int) -> tuple:
    """Return (piece_type, color) from tensor channel index."""
    if channel < 6:
        return list(PIECE_TYPE_MAP.keys())[channel], chess.WHITE
    elif channel < 12:
        return list(PIECE_TYPE_MAP.keys())[channel - 6], chess.BLACK
    return None, None


def _is_promotion_move(board_from: chess.Board, from_sq: int, to_sq: int, from_ch: int, to_ch: int) -> tuple:
    """Check if this is a promotion and return (is_promo, promo_piece).

    Promotion: piece disappearing is a PAWN, piece appearing is Q/R/B/N on promotion rank.
    """
    piece_type_from, color = _piece_from_channel(from_ch)
    piece_type_to, _ = _piece_from_channel(to_ch)

    from_rank = chess.square_rank(from_sq)
    to_rank = chess.square_rank(to_sq)

    # Promotion: pawn moves to last rank and becomes Q/R/B/N
    if piece_type_from != chess.PAWN:
        return False, None

    # White promotes on rank 7->8 (from_rank=6, to_rank=7)
    # Black promotes on rank 2->1 (from_rank=1, to_rank=0)
    if color == chess.WHITE and from_rank == 6 and to_rank == 7:
        # Piece appearing should be Q/R/B/N (not pawn)
        if piece_type_to in [chess.QUEEN, chess.KNIGHT, chess.BISHOP, chess.ROOK]:
            return True, piece_type_to
    if color == chess.BLACK and from_rank == 1 and to_rank == 0:
        if piece_type_to in [chess.QUEEN, chess.KNIGHT, chess.BISHOP, chess.ROOK]:
            return True, piece_type_to

    return False, None


def derive_move_fast(tensor_from: np.ndarray, tensor_to: np.ndarray) -> int:
    """
    Fast move derivation from two consecutive board tensors.

    Strategy:
    1. Find squares that changed (piece disappeared/appeared)
    2. Identify move type from pattern:
       - Normal: 1 from, 1 to, same piece type
       - Castling: king moves 2 squares, rook also moves
       - En passant: pawn moves diagonally, captured pawn on different square
       - Promotion: pawn disappears, piece appears on promotion rank
    3. Construct move and encode

    Returns action_id (0..4191) or -1 if ambiguous/invalid.
    """
    try:
        from_squares, to_squares, from_channels, to_channels = _find_changed_squares(tensor_from, tensor_to)

        if not from_squares or not to_squares:
            return -1

        turn = chess.WHITE if tensor_from[0, 0, SIDE_TO_MOVE] else chess.BLACK
        board = _tensor_to_board(tensor_from)

        # Normal move: exactly 1 piece moves from->to
        if len(from_squares) == 1 and len(to_squares) == 1:
            from_sq = from_squares[0]
            to_sq = to_squares[0]
            from_ch = from_channels[0]
            to_ch = to_channels[0]

            is_promo, promo_piece = _is_promotion_move(board, from_sq, to_sq, from_ch, to_ch)
            if is_promo:
                move = chess.Move(from_sq, to_sq, promotion=promo_piece)
                return encode_move(move)

            move = chess.Move(from_sq, to_sq)
            if move in board.legal_moves:
                return encode_move(move)
            return -1

        # Castling: king moves 2 squares, rook also moves
        if len(from_squares) == 2 and len(to_squares) == 2:
            king_from = king_to = None
            rook_from = rook_to = None

            for fs, ts, fc in zip(from_squares, to_squares, from_channels):
                pt, _ = _piece_from_channel(fc)
                if pt == chess.KING:
                    king_from, king_to = fs, ts
                elif pt == chess.ROOK:
                    rook_from, rook_to = fs, ts

            if king_from is not None and king_to is not None:
                move = chess.Move(king_from, king_to)
                if move in board.legal_moves:
                    return encode_move(move)

        # En passant: 3 squares change (2 from, 1 to)
        if len(from_squares) == 2 and len(to_squares) == 1:
            for fs, fc in zip(from_squares, from_channels):
                pt, _ = _piece_from_channel(fc)
                if pt == chess.PAWN:
                    for ts, tc in zip(to_squares, to_channels):
                        pt2, _ = _piece_from_channel(tc)
                        if pt2 == chess.PAWN:
                            move = chess.Move(fs, ts)
                            if move in board.legal_moves:
                                return encode_move(move)

        # Promotion with capture: 2 from (pawn + captured), 1 to (promoted piece)
        if len(from_squares) == 2 and len(to_squares) == 1:
            for fs, fc in zip(from_squares, from_channels):
                pt, _ = _piece_from_channel(fc)
                if pt == chess.PAWN:
                    for ts, tc in zip(to_squares, to_channels):
                        is_promo, promo_piece = _is_promotion_move(board, fs, ts, fc, tc)
                        if is_promo:
                            move = chess.Move(fs, ts, promotion=promo_piece)
                            if move in board.legal_moves:
                                return encode_move(move)

        # Fallback: try all legal moves (handles edge cases)
        for move in board.legal_moves:
            board.push(move)
            new_tensor = board_to_tensor(board)
            board.pop()

            if np.array_equal(new_tensor, tensor_to):
                return encode_move(move)

        return -1
    except Exception:
        return -1


from src.data.board_encoder import board_to_tensor


def derive_move_fast_from_fens(fen_from: str, fen_to: str) -> int:
    """Fast derivation from FEN strings (for compatibility with _derive_move_from_fens)."""
    board_from = chess.Board(fen_from)
    board_to = chess.Board(fen_to)

    tensor_from = board_to_tensor(board_from)
    tensor_to = board_to_tensor(board_to)

    return derive_move_fast(tensor_from, tensor_to)


def derive_move_from_chunk_fast(chunk_data: dict, window_start_idx: int, window_len: int = 1) -> int:
    """Fast drop-in replacement for _derive_move_label_from_chunk."""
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

        return derive_move_fast_from_fens(fen_from, fen_to)
    except Exception:
        return -1


if __name__ == "__main__":
    import time

    board = chess.Board()
    tensor1 = board_to_tensor(board)

    for move in board.legal_moves:
        board.push(move)
        tensor2 = board_to_tensor(board)
        board.pop()

        action_id = derive_move_fast(tensor1, tensor2)
        expected = encode_move(move)
        if action_id != expected:
            print(f"MISMATCH: {move.uci()} -> got {action_id}, expected {expected}")
        else:
            print(f"OK: {move.uci()} -> {action_id}")

    print("Self-test complete")