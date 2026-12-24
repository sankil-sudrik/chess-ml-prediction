"""Tests for the optional SpatialBranch of SequenceOutcomeModel."""
import chess
import numpy as np
import pytest
import torch

from src.data.board_encoder import board_to_tensor, encode_move
from src.models.sequence_outcome import SequenceOutcomeModel, SpatialBranch

# Same pieces; the rook can take the queen only in the first position.
QUEEN_HANGS = "7k/8/8/2R2q2/8/8/1K6/8 w - - 0 1"
QUEEN_SAFE = "7k/8/8/2R5/5q2/8/1K6/8 w - - 0 1"


def _inputs(*fens, seq_len=8, white=1600.0, black=1400.0):
    boards = np.stack([np.stack([board_to_tensor(chess.Board(f))] * seq_len) for f in fens])
    n = len(fens)
    return torch.from_numpy(boards), torch.full((n,), white), torch.full((n,), black)


def test_new_branch_does_not_change_old_predictions():
    torch.manual_seed(0)
    old = SequenceOutcomeModel().eval()
    new = SequenceOutcomeModel(spatial_branch=True).eval()
    result = new.load_state_dict(old.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith("spatial.") for k in result.missing_keys)
    x = _inputs(QUEEN_HANGS, chess.STARTING_FEN)
    with torch.no_grad():
        for a, b in zip(old(*x), new(*x)):
            assert torch.equal(a, b)


def test_model_can_learn_piece_locations():
    """Old model gives both positions the same output; the new one separates them."""
    x = _inputs(QUEEN_HANGS, QUEEN_SAFE)
    target = torch.tensor([2, 0])

    torch.manual_seed(0)
    old = SequenceOutcomeModel().eval()
    with torch.no_grad():
        out = old(*x)[0]
    assert torch.allclose(out[0], out[1], atol=1e-5)

    new = SequenceOutcomeModel(spatial_branch=True).train()
    opt = torch.optim.Adam(new.spatial.parameters(), lr=1e-3)
    for _ in range(60):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(new(*x)[0], target).backward()
        opt.step()
    new.eval()
    with torch.no_grad():
        assert new(*x)[0].argmax(1).tolist() == [2, 0]


def _all_moves(turn):
    """Every from/to pair plus every promotion for the given side."""
    moves = [chess.Move(a, b) for a in range(64) for b in range(64)]
    start, end = (6, 7) if turn else (1, 0)
    for f in range(8):
        for t in (f - 1, f, f + 1):
            if 0 <= t <= 7:
                for p in (chess.QUEEN, chess.KNIGHT, chess.BISHOP, chess.ROOK):
                    moves.append(chess.Move(chess.square(f, start), chess.square(t, end), p))
    return moves


@pytest.mark.parametrize("turn", [chess.WHITE, chess.BLACK])
def test_move_scores_use_encode_move_order(turn):
    """Give every (from, to, promotion) a unique score and look it up by action id."""
    branch = SpatialBranch(channels=2, blocks=0, move_dim=2).double()
    feat = torch.zeros(1, 2, 8, 8, dtype=torch.double)
    for sq in range(64):  # channel 0 = square number, channel 1 = 1
        feat[0, 0, 7 - chess.square_rank(sq), chess.square_file(sq)] = sq
    feat[0, 1] = 1
    with torch.no_grad():
        branch.move_scale = 1.0
        # score(from, to) = from * 64 + to
        branch.move_from.weight.copy_(torch.tensor([[64.0, 0], [0, 1]]).view(2, 2, 1, 1))
        branch.move_from.bias.zero_()
        branch.move_to.weight.copy_(torch.tensor([[0.0, 1], [1, 0]]).view(2, 2, 1, 1))
        # promotion score = from * 100 + piece * 3 + direction
        branch.promotion.weight.copy_(
            torch.stack([torch.full((12,), 100.0), torch.arange(12.0)], 1).view(12, 2, 1, 1)
        )
        logits = branch._move_logits(feat, torch.tensor([turn]))[0]
    assert logits.shape == (4192,)
    pieces = [chess.QUEEN, chess.KNIGHT, chess.BISHOP, chess.ROOK]
    for m in _all_moves(turn):
        if m.promotion is None:
            expected = m.from_square * 64 + m.to_square
        else:
            step = chess.square_file(m.to_square) - chess.square_file(m.from_square)
            direction = {0: 0, -1: 1, 1: 2}[step]
            expected = m.from_square * 100 + pieces.index(m.promotion) * 3 + direction
        assert logits[encode_move(m)].item() == pytest.approx(expected), m.uci()


def test_ratings_are_seen_from_the_player_to_move():
    """Swapping side to move and ratings together keeps the same Elo planes."""
    branch = SpatialBranch(blocks=0)
    seen = []
    branch.input.register_forward_pre_hook(lambda _m, a: seen.append(a[0][:, -3:, 0, 0]))
    white_fen, black_fen = QUEEN_SAFE, QUEEN_SAFE.replace(" w ", " b ")
    branch(*_inputs(white_fen, white=1800.0, black=1400.0))
    branch(*_inputs(black_fen, white=1400.0, black=1800.0))
    assert torch.allclose(seen[0], seen[1])
    assert seen[0][0].tolist() == pytest.approx([0.6, -0.2, 1.0])


def test_single_board_window():
    model = SequenceOutcomeModel(spatial_branch=True).eval()
    outcome, move = model(*_inputs(chess.STARTING_FEN, seq_len=1))
    assert outcome.shape == (1, 3) and move.shape == (1, 4192)


@pytest.mark.parametrize("size", [None, (32, 3), (96, 6)])
def test_model_size_is_read_from_saved_weights(size):
    """Checkpoints of any branch size, or without the branch, load back exactly."""
    kwargs = {} if size is None else dict(
        spatial_branch=True, spatial_channels=size[0], spatial_blocks=size[1])
    saved = SequenceOutcomeModel(**kwargs).state_dict()
    SequenceOutcomeModel.for_state_dict(saved).load_state_dict(saved)  # strict


def test_far_apart_squares_can_influence_each_other():
    """With the default size, a1 can affect the features of h8."""
    branch = SpatialBranch().eval()
    x = torch.randn(1, branch.IN_CHANNELS, 8, 8, requires_grad=True)
    branch.blocks(branch.input(x))[0, :, 0, 7].sum().backward()
    assert x.grad[0, :, 7, 0].abs().sum() > 0
