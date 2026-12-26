"""End-to-end test of scripts/compare_checkpoints.py on random legal games."""
import json
import random
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from src.data.board_encoder import board_to_tensor, encode_move
from src.models.sequence_outcome import SequenceOutcomeModel
from scripts.compare_checkpoints import legal_mask

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_checkpoints.py"


def _write_games(path, games=4, plies=30):
    rng, rows = random.Random(0), []
    for g in range(games):
        board = chess.Board()
        for ply in range(plies):
            rows.append((board_to_tensor(board), g % 3, f"g{g}", ply, 1500 + 200 * g, 1700, board.fen()))
            board.push(rng.choice(list(board.legal_moves)))
    names = ["tensors", "outcomes", "game_ids", "plies", "white_elos", "black_elos", "fens"]
    np.savez(path, **{n: np.array(c) for n, c in zip(names, zip(*rows))})


def test_legal_mask_matches_python_chess():
    fens = [chess.STARTING_FEN, "r3k2r/P6p/8/8/8/8/p6P/R3K2R w KQkq - 0 1",
            "r3k2r/P6p/8/8/8/8/p6P/R3K2R b KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"]
    boards = [chess.Board(f) for f in fens]
    mask = legal_mask(np.stack([board_to_tensor(b) for b in boards]))
    for row, b in zip(mask, boards):
        assert set(row.nonzero().flatten().tolist()) == {encode_move(m) for m in b.legal_moves}


def _run(tmp_path, val, *extra, names=("old", "new")):
    ckpts = []
    for name in names:
        spatial = name == "new"
        torch.manual_seed(0)
        torch.save({"model_state_dict": SequenceOutcomeModel(spatial_branch=spatial).state_dict()},
                   tmp_path / f"{name}.pt")
        ckpts.append(f"{name}={tmp_path / name}.pt")
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--val_npz", str(val), "--checkpoints", *ckpts,
         "--output", str(tmp_path / "out.json"), *extra],
        capture_output=True, text=True, env={"PATH": "", "MOVE_CACHE_DIR": str(tmp_path / "mc")},
    )


def test_compare_old_and_new(tmp_path):
    val = tmp_path / "val_positions.npz"
    _write_games(val)
    done = _run(tmp_path, val)
    assert done.returncode == 0, done.stderr
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["positions"] == 4 * (30 - 8 + 1)
    assert out["valid_moves"] == 4 * (30 - 8)  # last window of a game has no next move
    new = out["models"]["new"]
    assert new["move top-1 (legal only)"] >= new["move top-1"]


def test_test_split_is_refused(tmp_path):
    val = tmp_path / "test_positions.npz"
    _write_games(val, games=1)
    done = _run(tmp_path, val)
    assert done.returncode != 0 and "test split" in done.stderr


def test_final_test_scores_one_model_on_test_files_only(tmp_path):
    test, val = tmp_path / "test_positions.npz", tmp_path / "val_positions.npz"
    _write_games(test)
    _write_games(val, games=1)
    done = _run(tmp_path, test, "--final_test", names=("new",))
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "out.json").read_text())["positions"] == 4 * (30 - 8 + 1)
    assert _run(tmp_path, test, "--final_test").returncode != 0  # two models
    assert _run(tmp_path, val, "--final_test", names=("new",)).returncode != 0  # not test files
