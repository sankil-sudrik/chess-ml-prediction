"""
Tests for PGN inspection functionality.
Verifies parsing of ratings, game results, move counts (plies vs full turns, odd vs even plies),
missing ratings, unknown results ('*'), and malformed games.
"""

import tempfile
from pathlib import Path
import unittest

from src.data.inspect_pgn import inspect_pgn_file, parse_elo


SAMPLE_PGN_CONTENT = """[Event "Rated Classical game"]
[Site "https://lichess.org/test1"]
[Date "2023.01.01"]
[White "GrandmasterA"]
[Black "GrandmasterB"]
[Result "1-0"]
[WhiteElo "2650"]
[BlackElo "2625"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0

[Event "Casual game with missing ratings and draw"]
[Site "https://lichess.org/test2"]
[Date "2023.01.02"]
[White "PlayerC"]
[Black "PlayerD"]
[Result "1/2-1/2"]
[WhiteElo "?"]
[BlackElo "1500"]

1. d4 d5 2. c4 c6 3. Nf3 Nf6 1/2-1/2

[Event "Blitz game with black win and odd plies ending on White"]
[Site "https://lichess.org/test3"]
[Date "2023.01.03"]
[White "PlayerE"]
[Black "PlayerF"]
[Result "0-1"]
[WhiteElo "1800"]
[BlackElo "1850"]

1. e4 e5 2. Nf3 Nc6 3. d4 0-1

[Event "Unfinished game with unknown result *"]
[Site "https://lichess.org/test4"]
[Date "2023.01.04"]
[White "PlayerG"]
[Black "PlayerH"]
[Result "*"]
[WhiteElo "2000"]
[BlackElo "?"]

1. e4 c5 2. Nf3 *

[Event "Malformed game with illegal move"]
[Site "https://lichess.org/test5"]
[Date "2023.01.05"]
[White "PlayerI"]
[Black "PlayerJ"]
[Result "1-0"]
[WhiteElo "1600"]
[BlackElo "1600"]

1. e4 e5 2. Qh5 Ke7 3. Qxe5# 1-0
"""


class TestPGNInspector(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.sample_pgn = Path(self.temp_dir.name) / "sample.pgn"
        self.sample_pgn.write_text(SAMPLE_PGN_CONTENT, encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parse_elo(self):
        self.assertEqual(parse_elo("2500"), 2500)
        self.assertIsNone(parse_elo("?"))
        self.assertIsNone(parse_elo(""))
        self.assertIsNone(parse_elo(None))
        self.assertIsNone(parse_elo("-"))
        self.assertIsNone(parse_elo("none"))
        self.assertIsNone(parse_elo("invalid"))
        self.assertIsNone(parse_elo("0"))
        self.assertIsNone(parse_elo("-100"))

    def test_inspect_sample_pgn(self):
        report = inspect_pgn_file(self.sample_pgn)

        # 1. Total games count
        self.assertEqual(report["total_games_read"], 5)

        # 2. Results distribution: distinguish '*', draws, wins
        expected_results = {"1-0": 2, "1/2-1/2": 1, "0-1": 1, "*": 1}
        self.assertEqual(report["results_distribution"], expected_results)
        self.assertEqual(report["unfinished_games"], 1)
        self.assertEqual(report["decisive_games"], 4)

        # 3. Missing ratings tracking
        # Game 2 (WhiteElo '?') and Game 4 (BlackElo '?')
        self.assertEqual(report["games_with_missing_ratings"], 2)

        # 4. Individual game assertions
        games = report["games"]
        
        # Game 1: 5 full turns (10 plies: 5 by White, 5 by Black), 1-0
        g1 = games[0]
        self.assertEqual(g1["white_elo"], 2650)
        self.assertEqual(g1["black_elo"], 2625)
        self.assertEqual(g1["result"], "1-0")
        self.assertEqual(g1["plies"], 10)
        self.assertEqual(g1["completed_full_turns"], 5)
        self.assertEqual(g1["ended_on_color"], "Black")

        # Game 2: 3 full turns (6 plies), 1/2-1/2 (Draw)
        g2 = games[1]
        self.assertIsNone(g2["white_elo"])
        self.assertEqual(g2["black_elo"], 1500)
        self.assertEqual(g2["result"], "1/2-1/2")
        self.assertEqual(g2["plies"], 6)
        self.assertEqual(g2["completed_full_turns"], 3)
        self.assertEqual(g2["ended_on_color"], "Black")

        # Game 3: ODD PLIES test: 5 plies (e4, e5, Nf3, Nc6, d4), Black resigns -> 0-1
        g3 = games[2]
        self.assertEqual(g3["white_elo"], 1800)
        self.assertEqual(g3["black_elo"], 1850)
        self.assertEqual(g3["result"], "0-1")
        self.assertEqual(g3["plies"], 5)
        self.assertEqual(g3["completed_full_turns"], 2)
        self.assertEqual(g3["full_turns_float"], 2.5)
        self.assertEqual(g3["ended_on_color"], "White")

        # Game 4: Unfinished / unknown result '*'
        g4 = games[3]
        self.assertEqual(g4["result"], "*")
        self.assertIn("ResultNotDecisive (got '*')", g4["missing_fields"])
        self.assertEqual(g4["plies"], 3)  # e4, c5, Nf3
        self.assertEqual(g4["ended_on_color"], "White")

        # Game 5: Checkmate on turn 3 (5 plies)
        g5 = games[4]
        self.assertEqual(g5["result"], "1-0")
        self.assertEqual(g5["plies"], 5)

        # 5. Averages check - verify exclusion of None/missing ratings, not replaced with zero!
        # Known White Elos: 2650, 1800, 2000, 1600 -> sum 8050 / 4 = 2012.5
        self.assertEqual(report["avg_white_elo"], 2012.5)
        # Known Black Elos: 2625, 1500, 1850, 1600 -> sum 7575 / 4 = 1893.8
        self.assertEqual(report["avg_black_elo"], 1893.8)

    def test_malformed_game_handling(self):
        """Verify that malformed PGN tokens or syntax do not crash inspection."""
        corrupted_content = """[Event "Normal Game"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]
[WhiteElo "1500"]
[BlackElo "1500"]

1. e4 e5 1-0

This is corrupted text without PGN headers or structure ??? %%%
1. e4 ??? invalid move tokens that break parsing

[Event "Next Valid Game"]
[White "Player3"]
[Black "Player4"]
[Result "0-1"]
[WhiteElo "1600"]
[BlackElo "1600"]

1. d4 d5 0-1
"""
        corrupted_file = Path(self.temp_dir.name) / "corrupted.pgn"
        corrupted_file.write_text(corrupted_content, encoding="utf-8")

        # Must not raise an uncaught exception
        report = inspect_pgn_file(corrupted_file)
        self.assertGreaterEqual(report["total_games_read"], 2)


if __name__ == "__main__":
    unittest.main()
