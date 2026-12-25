"""Tests for scripts/outcome_baselines.py."""
import json
import os
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np

from scripts.outcome_baselines import features
from src.data.board_encoder import board_to_tensor

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "outcome_baselines.py"


def test_features_count_material_from_whites_side():
    start = chess.Board()
    no_black_queen = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    x = features(np.stack([board_to_tensor(b) for b in (start, no_black_queen)]),
                 np.array([1600.0, 1500.0]), np.array([1500.0, 1700.0]), np.array([0, 9]))
    assert x[:, :3].tolist() == [[100, 100, 1550], [-200, 200, 1600]]
    assert x[0, 3:9].tolist() == [0, 0, 0, 0, 0, 0]
    assert x[1, 3:9].tolist() == [0, 0, 0, 0, 1, 9]
    assert x[:, 10].tolist() == [78, 69]
    assert x[:, -2:].tolist() == [[1, 0], [0, 9]]  # side to move, ply


def _write(path, games, rng, plies=12):
    """Synthetic games where the side with an extra queen always wins."""
    boards = {
        2: chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        0: chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"),
        1: chess.Board(),
    }
    tensors = {k: board_to_tensor(b) for k, b in boards.items()}
    rows = []
    for g in range(games):
        y = g % 3
        elo = rng.integers(1000, 2000, 2)
        rows += [(tensors[y], y, f"g{g}", p, elo[0], elo[1]) for p in range(plies)]
    names = ["tensors", "outcomes", "game_ids", "plies", "white_elos", "black_elos"]
    np.savez(path, **{n: np.array(c) for n, c in zip(names, zip(*rows))})


def _run(tmp_path, split="train"):
    rng, manifests = np.random.default_rng(0), {}
    for name in ("train", "val"):
        paths = []
        for i in range(3):
            folder = tmp_path / f"{name}{i}"
            folder.mkdir()
            file_split = split if name == "train" else name
            paths.append(str(folder / f"{file_split}_positions.npz"))
            _write(paths[-1], 90, rng)
        manifests[name] = tmp_path / f"{name}.json"
        manifests[name].write_text(json.dumps({"chunks": paths}))
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--train_npz", str(manifests["train"]), "--val_npz", str(manifests["val"]),
         "--val_max_windows", "300", "--num_chunks", "2", "--train_sample_frac", "0.2",
         "--train_chunks_per_epoch", "1", "--epochs", "2", "--output", str(tmp_path / "out.json")],
        capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"},
    )


def test_material_beats_ratings_when_material_decides(tmp_path):
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["positions"] == 300
    models = out["models"]
    assert models["+pieces"]["outcome accuracy"] == 100
    assert models["+pieces trees"]["outcome accuracy"] == 100
    assert models["ratings"]["outcome accuracy"] < 60
    for epoch in out["epochs"]:  # 20% of 3 x 90 x 5 windows, all from one file of 90 games
        assert epoch["positions"] == 270
        assert 80 <= epoch["games"] <= 90


def test_test_split_is_refused(tmp_path):
    done = _run(tmp_path, split="test")
    assert done.returncode != 0 and "test split" in done.stderr
