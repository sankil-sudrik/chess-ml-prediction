import unittest
from pathlib import Path

from src.data.load_csv import process_csv, _csv_result_to_pgn
from src.data.build_dataset import OUTCOME_MAP

class TestLoadCSV(unittest.TestCase):
    def _write_csv(self, rows: list[str]) -> Path:
        """Create a temporary CSV file in scratch/ with the given rows (including header)."""
        csv_path = Path("scratch/tmp_test.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(rows) + "\n"
        csv_path.write_text(content, encoding="utf-8")
        return csv_path

    def test_basic_loading(self):
        # Fixture: white win (g1) and draw (g2) should be accepted, short game (g3) rejected.
        rows = [
            "id,rated,created_at,last_move_at,turns,victory_status,winner,increment_code,white_id,white_rating,black_id,black_rating,moves,opening_eco,opening_name,opening_ply",
            "g1,TRUE,1.600e12,1.600e12,15,resign,white,5+0,w1,1500,b1,1450,e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5, B00,King's Pawn,5",
            "g2,FALSE,1.600e12,1.600e12,10,draw,draw,0+0,w2,1200,b2,1190,d4 d5 c4 c6 Nf3 Nf6 Nc3 e6 e3 Nbd7 Bd3 dxc4 Bxc4 b5, D10,Slav Defense,5",
            "g3,TRUE,1.600e12,1.600e12,8,resign,black,3+2,w3,1300,b3,1500,e4 e5 Nf3, B00,King's Pawn,3",
        ]
        csv_path = self._write_csv(rows)
        result = process_csv(csv_path, min_plies=5)
        self.assertEqual(result["summary"]["accepted"], 2)
        labels = [g["outcome_label"] for g in result["accepted_games"]]
        self.assertIn(OUTCOME_MAP["1-0"], labels)          # white win
        self.assertIn(OUTCOME_MAP["1/2-1/2"], labels)      # draw
        self.assertEqual(result["summary"]["rejection_counts"]["short_game"], 1)
        csv_path.unlink()

    def test_white_win_label(self):
        """Directly test result mapping for a white win."""
        pgn = _csv_result_to_pgn(victory_status="resign", winner="white")
        self.assertEqual(pgn, "1-0")
        self.assertEqual(OUTCOME_MAP[pgn], OUTCOME_MAP["1-0"])

    def test_black_win_label(self):
        """Directly test result mapping for a black win."""
        pgn = _csv_result_to_pgn(victory_status="resign", winner="black")
        self.assertEqual(pgn, "0-1")
        self.assertEqual(OUTCOME_MAP[pgn], OUTCOME_MAP["0-1"])

    def test_unknown_status_with_valid_winner(self):
        """Directly test result mapping for unknown status but valid white winner."""
        pgn = _csv_result_to_pgn(victory_status="foobar", winner="white")
        self.assertEqual(pgn, "1-0")
        self.assertEqual(OUTCOME_MAP[pgn], OUTCOME_MAP["1-0"])

    def test_invalid_winner(self):
        rows = [
            "id,rated,created_at,last_move_at,turns,victory_status,winner,increment_code,white_id,white_rating,black_id,black_rating,moves,opening_eco,opening_name,opening_ply",
            "i1,TRUE,1.600e12,1.600e12,12,resign,green,5+0,wA,1500,bA,1450,e4 e5 Nf3 Nc6, B00,King's Pawn,5",
        ]
        csv_path = self._write_csv(rows)
        result = process_csv(csv_path)
        self.assertEqual(result["summary"]["accepted"], 0)
        self.assertEqual(result["summary"]["rejection_counts"]["invalid_result"], 1)
        csv_path.unlink()

    def test_malformed_san(self):
        rows = [
            "id,rated,created_at,last_move_at,turns,victory_status,winner,increment_code,white_id,white_rating,black_id,black_rating,moves,opening_eco,opening_name,opening_ply",
            "m1,TRUE,1.600e12,1.600e12,12,draw,draw,0+0,wA,1500,bA,1450,e4 e5 illegal_move, B00,King's Pawn,5",
        ]
        csv_path = self._write_csv(rows)
        result = process_csv(csv_path)
        self.assertEqual(result["summary"]["accepted"], 0)
        self.assertEqual(result["summary"]["rejection_counts"]["malformed_moves"], 1)
        csv_path.unlink()

    def test_short_game_rejection(self):
        rows = [
            "id,rated,created_at,last_move_at,turns,victory_status,winner,increment_code,white_id,white_rating,black_id,black_rating,moves,opening_eco,opening_name,opening_ply",
            "s1,TRUE,1.600e12,1.600e12,8,draw,draw,0+0,wA,1500,bA,1450,e4 e5 Nf3, B00,King's Pawn,3",
        ]
        csv_path = self._write_csv(rows)
        result = process_csv(csv_path)  # default min_plies=10, this game is short
        self.assertEqual(result["summary"]["accepted"], 0)
        self.assertEqual(result["summary"]["rejection_counts"]["short_game"], 1)
        csv_path.unlink()

if __name__ == "__main__":
    unittest.main()
