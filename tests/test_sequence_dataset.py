"""
tests/test_sequence_dataset.py
==============================
Unit tests for the ``SequenceDataset`` which builds chronological windows
from the NPZ files produced by ``build_dataset.py``.
"""

import pathlib
import tempfile
import unittest
import numpy as np
import torch

from src.models.sequence_dataset import SequenceDataset

class TestSequenceDataset(unittest.TestCase):
    def setUp(self):
        # Create a synthetic NPZ with two games and one short game
        # Game A: 10 positions, id "gameA"
        # Game B: 5 positions, id "gameB"
        # Game C: 3 positions (shorter than window_len=4) – should be ignored
        self.window_len = 4
        self.stride = 2

        tensors = []
        outcomes = []
        game_ids = []
        plies = []
        white_elos = []
        black_elos = []

        # Helper to append positions for a game
        def add_game(gid, n_positions, outcome, white_elo, black_elo):
            for i in range(n_positions):
                # dummy board tensor – all zeros; shape (8,8,18)
                tensors.append(np.zeros((8, 8, 18), dtype=np.uint8))
                outcomes.append(outcome)
                game_ids.append(gid.encode())
                plies.append(i + 1)  # plies start at 1
                white_elos.append(white_elo)
                black_elos.append(black_elo)

        add_game('gameA', 10, 0, 1500, 1400)
        add_game('gameB', 5, 2, 2000, 1900)
        add_game('gameC', 3, 1, 1600, 1500)  # should be dropped

        self.npz_path = pathlib.Path(tempfile.gettempdir()) / 'synthetic_test.npz'
        np.savez(
            self.npz_path,
            tensors=np.array(tensors),
            outcomes=np.array(outcomes, dtype=np.int8),
            game_ids=np.array(game_ids),
            plies=np.array(plies, dtype=np.int32),
            white_elos=np.array(white_elos, dtype=np.int32),
            black_elos=np.array(black_elos, dtype=np.int32),
        )

    def tearDown(self):
        if self.npz_path.exists():
            self.npz_path.unlink()

    def test_window_construction(self):
        ds = SequenceDataset(self.npz_path, window_len=self.window_len, stride=self.stride)
        # Expected windows: gameA -> starts at 0,2,4,6 (4 windows)
        # gameB -> starts at 0 (1 window) because 5-4+1 =2 positions left, stride 2 discards second start
        # gameC is too short -> 0 windows
        self.assertEqual(len(ds), 5)
        # Verify that each window belongs to a single game and respects ordering
        for idx in range(len(ds)):
            positions, white, black, label, move_label = ds[idx]
            # positions shape should be (window_len, 8, 8, 18)
            self.assertEqual(positions.shape, (self.window_len, 8, 8, 18))
            self.assertTrue(isinstance(positions, torch.Tensor))
            # white/black/label are scalars
            self.assertTrue(isinstance(white, torch.Tensor) and white.numel() == 1)
            self.assertTrue(isinstance(black, torch.Tensor) and black.numel() == 1)
            self.assertTrue(isinstance(label, torch.Tensor) and label.numel() == 1)
            # move_label should be an int (either -1 or a valid move ID)
            self.assertTrue(isinstance(move_label, int))
            # Check that the rating values correspond to the first position of the window
            # (by construction they are constant within a game)
            first_idx = ds._windows[idx][0]
            self.assertEqual(float(white), float(ds.white_elos[first_idx]))
            self.assertEqual(float(black), float(ds.black_elos[first_idx]))
            self.assertEqual(int(label), int(ds.outcomes[first_idx]))

    def test_no_cross_game_windows(self):
        ds = SequenceDataset(self.npz_path, window_len=self.window_len, stride=1)
        # Walk through windows and ensure that the underlying game_id does not change
        for idx in range(len(ds)):
            start_idx, gid = ds._windows[idx]
            # All positions in the window belong to the same gid by construction
            # Verify by checking the game_id array slice
            slice_ids = ds.game_ids[start_idx:start_idx + self.window_len]
            # All entries must be equal to gid
            self.assertTrue(np.all(slice_ids == gid))

    def test_early_position_handling(self):
        # Use a window_len larger than any game length to ensure dataset is empty
        ds = SequenceDataset(self.npz_path, window_len=20, stride=1)
        self.assertEqual(len(ds), 0)

if __name__ == "__main__":
    unittest.main()

