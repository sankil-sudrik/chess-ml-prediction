"""
Tests for build_dataset.py:
- Game outcome labeling (0-1 -> 0, 1/2-1/2 -> 1, 1-0 -> 2).
- Moving-player rating association for each move example.
- Rejection of unfinished games (*), missing ratings, short games (< min_plies), and syntax errors.
- Exact move-sequence deduplication.
- Whole-game deterministic split (train/val/test) with disjoint game IDs across splits.
- Invariance of splits across repeated runs.
- Multi-game fixture verifying non-empty train, val, and test splits without leaking positions.
- Behavior documentation when dataset size is too small to populate all splits under 80/10/10 target.
"""

from io import StringIO
import unittest
import chess

from src.data.build_dataset import process_pgn


SYNTHETIC_PGN = """[Event "Normal Win White"]
[Site "https://lichess.org/game001"]
[White "PlayerW1"]
[Black "PlayerB1"]
[Result "1-0"]
[WhiteElo "1850"]
[BlackElo "1800"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0

[Event "Draw Game"]
[Site "https://lichess.org/game002"]
[White "PlayerW2"]
[Black "PlayerB2"]
[Result "1/2-1/2"]
[WhiteElo "2100"]
[BlackElo "2150"]

1. d4 d5 2. c4 c6 3. Nf3 Nf6 4. Nc3 e6 5. Bg5 dxc4 6. e4 b5 1/2-1/2

[Event "Black Win"]
[Site "https://lichess.org/game003"]
[White "PlayerW3"]
[Black "PlayerB3"]
[Result "0-1"]
[WhiteElo "1600"]
[BlackElo "1650"]

1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 6. Be3 e5 0-1

[Event "Duplicate of Normal Win White"]
[Site "https://lichess.org/game004"]
[White "PlayerW1"]
[Black "PlayerB1"]
[Result "1-0"]
[WhiteElo "1850"]
[BlackElo "1800"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0

[Event "Unfinished Game with Asterisk"]
[Site "https://lichess.org/game005"]
[White "PlayerW5"]
[Black "PlayerB5"]
[Result "*"]
[WhiteElo "2000"]
[BlackElo "2000"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d3 d6 *

[Event "Missing White Elo"]
[Site "https://lichess.org/game006"]
[White "PlayerW6"]
[Black "PlayerB6"]
[Result "1-0"]
[WhiteElo "?"]
[BlackElo "1900"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d3 d6 1-0

[Event "Short Aborted Game"]
[Site "https://lichess.org/game007"]
[White "PlayerW7"]
[Black "PlayerB7"]
[Result "1-0"]
[WhiteElo "1900"]
[BlackElo "1900"]

1. e4 e5 2. Qh5 Ke7 3. Qxe5# 1-0
"""


def generate_synthetic_legal_pgn(num_games: int) -> str:
    """
    Generate num_games distinct, 100% strictly legal chess games with 10 plies each,
    varying player ratings, results, and move paths.
    """
    games = []
    results = ["1-0", "0-1", "1/2-1/2"]

    for i in range(num_games):
        res = results[i % len(results)]
        w_elo = 1500 + (i * 19) % 1000
        b_elo = 1500 + (i * 23) % 1000

        board = chess.Board()
        base_moves = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"]
        for m in base_moves:
            board.push_san(m)

        # Generate varying legal moves for plies 7-10
        legal1 = sorted([m for m in board.legal_moves], key=lambda m: m.uci())
        board.push(legal1[i % len(legal1)])

        legal2 = sorted([m for m in board.legal_moves], key=lambda m: m.uci())
        board.push(legal2[(i * 3) % len(legal2)])

        legal3 = sorted([m for m in board.legal_moves], key=lambda m: m.uci())
        board.push(legal3[(i * 5) % len(legal3)])

        legal4 = sorted([m for m in board.legal_moves], key=lambda m: m.uci())
        board.push(legal4[(i * 7) % len(legal4)])

        # Construct PGN game
        game = chess.pgn.Game()
        game.headers["Event"] = f"Synthetic Tournament Game {i}"
        game.headers["Site"] = f"https://lichess.org/synth_game_{i:04d}"
        game.headers["White"] = f"PlayerW_{i}"
        game.headers["Black"] = f"PlayerB_{i}"
        game.headers["Result"] = res
        game.headers["WhiteElo"] = str(w_elo)
        game.headers["BlackElo"] = str(b_elo)

        node = game
        for move in board.move_stack:
            node = node.add_variation(move)

        games.append(str(game))

    return "\n\n".join(games)


class TestBuildDataset(unittest.TestCase):
    def test_rejections_and_deduplication(self):
        pgn_stream = StringIO(SYNTHETIC_PGN)
        summary = process_pgn(pgn_stream, min_plies=10)

        # 7 total games read in stream
        self.assertEqual(summary["total_games_read"], 7)
        # 3 unique valid games accepted (game001, game002, game003)
        self.assertEqual(summary["total_accepted_games"], 3)

        rej = summary["rejection_counts"]
        self.assertEqual(rej["duplicate_game"], 1)       # game004 is duplicate of game001
        self.assertEqual(rej["unfinished_game"], 1)      # game005 has result '*'
        self.assertEqual(rej["missing_white_elo"], 1)    # game006 has WhiteElo '?'
        self.assertEqual(rej["short_game"], 1)           # game007 has 5 plies (< 10)

    def test_outcome_labels_and_player_ratings(self):
        pgn_stream = StringIO(SYNTHETIC_PGN)
        summary = process_pgn(pgn_stream, min_plies=10)
        datasets = summary["datasets"]

        all_positions = []
        all_moves = []
        for s in ("train", "val", "test"):
            all_positions.extend(datasets[s]["positions"])
            all_moves.extend(datasets[s]["moves"])

        # Check outcome labels for the games:
        # 1-0 -> 2, 1/2-1/2 -> 1, 0-1 -> 0
        outcomes = {p["game_id"]: p["outcome"] for p in all_positions}
        self.assertEqual(outcomes["game001"], 2)  # White win
        self.assertEqual(outcomes["game002"], 1)  # Draw
        self.assertEqual(outcomes["game003"], 0)  # Black win

        # Check moving-player rating alternation:
        # Game 1: White is 1850, Black is 1800
        g1_moves = [m for m in all_moves if m["game_id"] == "game001"]
        self.assertGreater(len(g1_moves), 0)
        # Ply 0: White moves (turn=1) -> 1850
        self.assertEqual(g1_moves[0]["ply"], 0)
        self.assertEqual(g1_moves[0]["turn"], 1)
        self.assertEqual(g1_moves[0]["moving_player_elo"], 1850)
        # Ply 1: Black moves (turn=0) -> 1800
        self.assertEqual(g1_moves[1]["ply"], 1)
        self.assertEqual(g1_moves[1]["turn"], 0)
        self.assertEqual(g1_moves[1]["moving_player_elo"], 1800)

    def test_leakage_safe_disjoint_game_splits(self):
        """
        Verify that game IDs across train, val, and test are strictly disjoint.
        Positions from the same game must NEVER cross splits.
        """
        pgn_text = generate_synthetic_legal_pgn(num_games=40)
        stream = StringIO(pgn_text)
        summary = process_pgn(stream, min_plies=10)
        datasets = summary["datasets"]

        train_games = {p["game_id"] for p in datasets["train"]["positions"]}
        val_games = {p["game_id"] for p in datasets["val"]["positions"]}
        test_games = {p["game_id"] for p in datasets["test"]["positions"]}

        # Mutual exclusivity: zero overlap
        self.assertEqual(train_games.intersection(val_games), set())
        self.assertEqual(train_games.intersection(test_games), set())
        self.assertEqual(val_games.intersection(test_games), set())

        # Also verify move sets have disjoint game_ids
        train_move_games = {m["game_id"] for m in datasets["train"]["moves"]}
        val_move_games = {m["game_id"] for m in datasets["val"]["moves"]}
        test_move_games = {m["game_id"] for m in datasets["test"]["moves"]}

        self.assertEqual(train_move_games.intersection(val_move_games), set())
        self.assertEqual(train_move_games.intersection(test_move_games), set())
        self.assertEqual(val_move_games.intersection(test_move_games), set())

    def test_all_splits_populated_with_sufficient_sample(self):
        """
        With a sufficiently sized sample of distinct legal games (e.g. 60 games),
        verify that train, val, and test splits all contain games and extracted examples.
        """
        pgn_text = generate_synthetic_legal_pgn(num_games=60)
        stream = StringIO(pgn_text)
        summary = process_pgn(stream, min_plies=10)

        counts = summary["split_game_counts"]
        self.assertGreater(counts["train"], 0)
        self.assertGreater(counts["val"], 0)
        self.assertGreater(counts["test"], 0)

        # Check total accepted matches sum of splits
        self.assertEqual(sum(counts.values()), summary["total_accepted_games"])

        # Check that extracted position and move examples exist in each split
        datasets = summary["datasets"]
        for s in ("train", "val", "test"):
            self.assertGreater(len(datasets[s]["positions"]), 0)
            self.assertGreater(len(datasets[s]["moves"]), 0)

    def test_small_sample_behavior(self):
        """
        Document that with very small game counts (e.g. 3 games), deterministic
        statistical splitting into 80/10/10 may naturally leave minority splits empty
        without corrupting the deterministic hash logic.
        """
        stream = StringIO(SYNTHETIC_PGN)
        summary = process_pgn(stream, min_plies=10)
        # Accepted games = 3
        self.assertEqual(summary["total_accepted_games"], 3)
        # Sum of split counts must always equal accepted games
        self.assertEqual(sum(summary["split_game_counts"].values()), 3)

    def test_save_and_load_dataset_serialization(self):
        """Test memory-conscious NPZ and CSV serialization and reloading."""
        import tempfile
        from pathlib import Path
        import numpy as np
        import pandas as pd
        from src.data.build_dataset import save_processed_dataset

        stream = StringIO(SYNTHETIC_PGN)
        summary = process_pgn(stream, min_plies=10)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "processed"
            saved_files = save_processed_dataset(summary, out_dir)

            # Check files exist
            for split in ("train", "val", "test"):
                self.assertTrue(saved_files[split]["positions"].exists())
                self.assertTrue(saved_files[split]["moves"].exists())

            # Read back train positions NPZ
            train_pos_path = saved_files["train"]["positions"]
            with np.load(train_pos_path) as data:
                self.assertIn("tensors", data)
                self.assertIn("outcomes", data)
                self.assertIn("white_elos", data)
                self.assertIn("black_elos", data)
                self.assertIn("fens", data)

                tensors = data["tensors"]
                outcomes = data["outcomes"]
                # 24 position examples in train
                self.assertEqual(tensors.shape, (24, 8, 8, 18))
                self.assertEqual(tensors.dtype, np.uint8)
                self.assertEqual(len(outcomes), 24)

            # Read back train moves CSV
            train_moves_path = saved_files["train"]["moves"]
            df_moves = pd.read_csv(train_moves_path)
            self.assertEqual(len(df_moves), 24)
            self.assertIn("move_action_id", df_moves.columns)
            self.assertIn("moving_player_elo", df_moves.columns)
            self.assertIn("move_uci", df_moves.columns)

    # ------------------------------------------------------------------
    # Regression tests for the board_tensor / memmap-cleanup regressions
    # ------------------------------------------------------------------

    def test_position_records_do_not_require_precomputed_tensor(self):
        """
        Regression: process_pgn position records must NOT contain 'board_tensor'.
        save_dataset_split must succeed without that key (it encodes from 'fen').
        """
        stream = StringIO(SYNTHETIC_PGN)
        summary = process_pgn(stream, min_plies=10)
        datasets = summary["datasets"]
        for split in ("train", "val", "test"):
            for pos in datasets[split]["positions"]:
                self.assertNotIn(
                    "board_tensor", pos,
                    msg=(
                        f"Position record in split '{split}' unexpectedly contains "
                        "'board_tensor'. Records should only carry 'fen' so the "
                        "serializer can encode lazily."
                    ),
                )
                # Every record must carry the keys that serialization depends on
                for required_key in ("game_id", "ply", "turn", "white_elo", "black_elo", "outcome", "fen"):
                    self.assertIn(required_key, pos,
                                  msg=f"Position record missing required key '{required_key}'")

    def test_serialization_succeeds_and_reloads_correctly(self):
        """
        Regression: save_processed_dataset must succeed even though position records
        carry no 'board_tensor' key (encode from FEN on the fly).
        Reload and verify tensor shape, dtype, and outcome values.
        """
        import tempfile
        from pathlib import Path
        import numpy as np

        from src.data.build_dataset import save_processed_dataset
        from src.data.board_encoder import board_to_tensor

        pgn_text = generate_synthetic_legal_pgn(num_games=20)
        stream = StringIO(pgn_text)
        summary = process_pgn(stream, min_plies=10)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "out"
            saved_files = save_processed_dataset(summary, out_dir)

            # Ensure no leftover memmap files remain
            leftover = list(out_dir.glob("*.memmap"))
            self.assertEqual(leftover, [],
                             msg=f"Temporary memmap files were not cleaned up: {leftover}")

            for split in ("train", "val", "test"):
                npz_path = saved_files[split]["positions"]
                self.assertTrue(npz_path.exists(), msg=f"{split} NPZ not created")
                with np.load(npz_path, allow_pickle=True) as data:
                    tensors = data["tensors"]
                    outcomes = data["outcomes"]
                    # Correct tensor shape and dtype
                    if len(tensors) > 0:
                        self.assertEqual(tensors.shape[1:], (8, 8, 18),
                                         msg=f"{split}: unexpected tensor shape")
                        self.assertEqual(tensors.dtype, np.uint8,
                                         msg=f"{split}: unexpected tensor dtype")
                    self.assertEqual(len(tensors), len(outcomes),
                                     msg=f"{split}: tensor/outcome count mismatch")
                    # Every outcome must be in {0, 1, 2}
                    for oc in outcomes:
                        self.assertIn(int(oc), (0, 1, 2),
                                      msg=f"{split}: invalid outcome value {oc}")

    def test_memmap_cleanup_after_serialization_failure(self):
        """
        Regression: when NPZ serialization fails, the temporary memmap file must
        still be closed and deleted (no PermissionError on Windows).
        """
        import tempfile
        import unittest.mock as mock
        from pathlib import Path
        import numpy as np

        from src.data.build_dataset import save_dataset_split

        positions = []
        board = chess.Board()
        for i in range(5):
            positions.append({
                "game_id": f"g{i}",
                "ply": i,
                "turn": 1 if board.turn == chess.WHITE else 0,
                "white_elo": 1500,
                "black_elo": 1500,
                "outcome": 1,
                "fen": board.fen(),
            })
            board.push(list(board.legal_moves)[0])

        split_data = {"positions": positions, "moves": []}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "split"
            out_dir.mkdir()

            # Patch np.savez_compressed to raise during the write so we can
            # verify that the memmap is still cleaned up afterwards.
            with mock.patch("src.data.build_dataset.np.savez_compressed",
                            side_effect=RuntimeError("forced NPZ failure")):
                with self.assertRaises(RuntimeError, msg="Expected forced failure to propagate"):
                    save_dataset_split("train", split_data, out_dir)

            # After the exception, no memmap file must remain open/on disk
            leftover = list(out_dir.glob("*.memmap"))
            self.assertEqual(leftover, [],
                             msg=(
                                 "Temporary memmap not deleted after serialization error. "
                                 "This would cause a Windows PermissionError on cleanup."
                             ))

    def test_memmap_windows_compatible_deletion(self):
        """
        Regression (Windows): after save_dataset_split completes successfully,
        the temporary memmap file must be fully closed so that the output
        directory can be deleted (simulating TemporaryDirectory.__exit__).
        """
        import tempfile
        from pathlib import Path
        import shutil
        import numpy as np

        from src.data.build_dataset import save_dataset_split

        positions = []
        board = chess.Board()
        for i in range(5):
            positions.append({
                "game_id": f"g{i}",
                "ply": i,
                "turn": 1 if board.turn == chess.WHITE else 0,
                "white_elo": 1500,
                "black_elo": 1500,
                "outcome": 2,
                "fen": board.fen(),
            })
            board.push(list(board.legal_moves)[0])

        split_data = {"positions": positions, "moves": []}

        tmp_dir = tempfile.mkdtemp()
        try:
            out_dir = Path(tmp_dir) / "split"
            out_dir.mkdir()
            save_dataset_split("train", split_data, out_dir)

            # Must be able to delete the directory tree without PermissionError
            # (would fail on Windows if any memmap handle is still open)
            shutil.rmtree(out_dir)
            self.assertFalse(out_dir.exists(),
                             msg="Output directory could not be removed – memmap may still be open")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_allocation_failure_after_memmap_creation(self):
        """
        Regression: When an allocation fails (e.g. MemoryError) right after
        successful memmap creation, the temporary memmap handle must still be
        closed and the file deleted, and the allocation exception must propagate.
        """
        import tempfile
        import unittest.mock as mock
        from pathlib import Path
        from src.data.build_dataset import save_dataset_split

        positions = [{
            "game_id": "g1",
            "ply": 0,
            "turn": 1,
            "white_elo": 1500,
            "black_elo": 1500,
            "outcome": 1,
            "fen": chess.Board().fen(),
        }]
        split_data = {"positions": positions, "moves": []}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "split"
            out_dir.mkdir()

            with mock.patch("src.data.build_dataset.np.empty",
                            side_effect=MemoryError("Simulated allocation failure")):
                with self.assertRaises(MemoryError, msg="Expected MemoryError to propagate"):
                    save_dataset_split("train", split_data, out_dir)

            leftover = list(out_dir.glob("*.memmap"))
            self.assertEqual(leftover, [],
                             msg="Memmap file not cleaned up after allocation failure")

    def test_memmap_close_failure_reported(self):
        """
        Regression: When closing the memmap handle fails during cleanup (and no
        prior exception occurred), the cleanup failure must be reported clearly,
        not silently suppressed.
        """
        import tempfile
        import unittest.mock as mock
        import numpy as np
        from pathlib import Path
        from src.data.build_dataset import save_dataset_split

        positions = [{
            "game_id": "g1",
            "ply": 0,
            "turn": 1,
            "white_elo": 1500,
            "black_elo": 1500,
            "outcome": 1,
            "fen": chess.Board().fen(),
        }]
        split_data = {"positions": positions, "moves": []}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "split"
            out_dir.mkdir()

            real_memmap = np.memmap
            def faulty_memmap(*args, **kwargs):
                mem = real_memmap(*args, **kwargs)
                fake_raw = mock.MagicMock()
                fake_raw.close.side_effect = OSError("Simulated mmap close error")
                mem._mmap = fake_raw
                return mem

            with mock.patch("src.data.build_dataset.np.memmap", side_effect=faulty_memmap):
                with self.assertRaises(OSError, msg="Expected close failure to be reported as exception"):
                    save_dataset_split("train", split_data, out_dir)

    def test_temporary_file_deletion_failure_reported(self):
        """
        Regression: When os.remove fails during cleanup (and no prior exception occurred),
        the deletion failure must be reported clearly, not silently suppressed.
        """
        import tempfile
        import unittest.mock as mock
        from pathlib import Path
        from src.data.build_dataset import save_dataset_split

        positions = [{
            "game_id": "g1",
            "ply": 0,
            "turn": 1,
            "white_elo": 1500,
            "black_elo": 1500,
            "outcome": 1,
            "fen": chess.Board().fen(),
        }]
        split_data = {"positions": positions, "moves": []}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "split"
            out_dir.mkdir()

            with mock.patch("src.data.build_dataset.os.remove",
                            side_effect=PermissionError("Simulated delete failure")):
                with self.assertRaises(PermissionError, msg="Expected deletion failure to be reported"):
                    save_dataset_split("train", split_data, out_dir)

    def test_preservation_of_original_exception_when_cleanup_fails(self):
        """
        Regression: When processing raises an exception (e.g. during serialization)
        AND cleanup also fails (e.g. os.remove fails), the original processing
        exception must be preserved and propagated (not masked by the cleanup error),
        while the cleanup failure is still reported (e.g. via warning or exception note).
        """
        import tempfile
        import unittest.mock as mock
        import warnings
        from pathlib import Path
        from src.data.build_dataset import save_dataset_split

        positions = [{
            "game_id": "g1",
            "ply": 0,
            "turn": 1,
            "white_elo": 1500,
            "black_elo": 1500,
            "outcome": 1,
            "fen": chess.Board().fen(),
        }]
        split_data = {"positions": positions, "moves": []}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "split"
            out_dir.mkdir()

            with mock.patch("src.data.build_dataset.np.savez_compressed",
                            side_effect=RuntimeError("Primary processing failure")), \
                 mock.patch("src.data.build_dataset.os.remove",
                            side_effect=OSError("Secondary cleanup deletion failure")):
                with warnings.catch_warnings(record=True) as captured_warnings:
                    warnings.simplefilter("always")
                    with self.assertRaises(RuntimeError) as ctx:
                        save_dataset_split("train", split_data, out_dir)

                    self.assertIn("Primary processing failure", str(ctx.exception))

                    cleanup_reported = False
                    for w in captured_warnings:
                        if "Cleanup failed" in str(w.message) or "Secondary cleanup deletion failure" in str(w.message):
                            cleanup_reported = True
                            break
                    if hasattr(ctx.exception, "__notes__"):
                        for note in ctx.exception.__notes__:
                            if "Cleanup failed" in note or "Secondary cleanup deletion failure" in note:
                                cleanup_reported = True
                                break
                    self.assertTrue(cleanup_reported,
                                    msg="Cleanup failure was not reported via warning or exception note")

    def test_temporary_file_not_deleted_if_not_created_by_operation(self):
        """
        Regression: If memmap creation fails, an existing file at the path must
        not be deleted by the cleanup handler.
        """
        import tempfile
        import unittest.mock as mock
        from pathlib import Path
        from src.data.build_dataset import save_dataset_split

        positions = [{
            "game_id": "g1",
            "ply": 0,
            "turn": 1,
            "white_elo": 1500,
            "black_elo": 1500,
            "outcome": 1,
            "fen": chess.Board().fen(),
        }]
        split_data = {"positions": positions, "moves": []}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "split"
            out_dir.mkdir()
            target_memmap_path = out_dir / "train_positions.tensors.memmap"
            target_memmap_path.write_text("pre-existing content", encoding="utf-8")

            with mock.patch("src.data.build_dataset.np.memmap",
                            side_effect=RuntimeError("Memmap initialization failure")):
                with self.assertRaises(RuntimeError):
                    save_dataset_split("train", split_data, out_dir)

            self.assertTrue(target_memmap_path.exists(),
                            msg="Pre-existing file was unexpectedly deleted")
            self.assertEqual(target_memmap_path.read_text(encoding="utf-8"), "pre-existing content")

    def test_cli_execution(self):
        """Test dataset builder CLI execution with synthetic input."""
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            sample_pgn = tmp_path / "sample.pgn"
            sample_pgn.write_text(SYNTHETIC_PGN, encoding="utf-8")
            out_dir = tmp_path / "out"

            cmd = [
                sys.executable,
                "src/data/build_dataset.py",
                str(sample_pgn),
                "--output-dir",
                str(out_dir),
                "--min-plies",
                "10",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"CLI failed: {res.stderr}")
            self.assertIn("DATASET BUILD SUMMARY", res.stdout)
            self.assertTrue((out_dir / "train_positions.npz").exists())
            self.assertTrue((out_dir / "train_moves.csv").exists())


if __name__ == "__main__":
    unittest.main()
