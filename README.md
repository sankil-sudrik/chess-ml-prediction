# Chess ML Predictor

An incremental machine learning project to model chess outcomes, rating-conditioned player moves, and interactive gameplay.

---

## Project Goals (Planned Roadmap)

1. **Position Evaluation:** Predict White win, draw, and Black win probabilities directly from board representations.
2. **Move Prediction:** Predict likely legal moves conditioned on player rating tiers from historical rated games.
3. **Playable Web Interface:** Deliver a responsive, two-player chess interface with live ML evaluations and move recommendations.

> **Current Status:** Foundation and validated data pipeline stages are completed. PGN validation, 8×8×18 board tensor encoding, 4192 promotion-aware move action mapping, leakage-safe whole-game dataset splitting, memory-conscious compressed serialization (NPZ/CSV), and CLI workflows are active and covered by 19 unit tests.
>
> **Important Note:** Machine learning model training, baseline evaluation, validation-based model selection, and web application development have **not** started yet.

---

## Directory Structure

```text
chess-ml-predictor/
├── .gitignore               # Windows, Python, dataset, and weight exclusions
├── requirements.txt         # Pinned reproducible dependencies
├── verify_env.py            # Environment & dependency sanity checker
├── data/                    # (Ignored in Git) Local dataset storage
│   ├── raw/                 # Local raw PGN files / downloads
│   └── processed/           # Processed NPZ position tensors & CSV move datasets
├── notebooks/               # Exploratory data analysis and experiments
├── src/
│   ├── __init__.py
│   └── data/
│       ├── __init__.py
│       ├── inspect_pgn.py   # CLI tool to inspect and validate PGN headers & moves
│       ├── board_encoder.py # 8x8x18 uint8 tensor & 4192 promotion-aware move encoder
│       └── build_dataset.py # Game filter, move deduplication, split & serialization CLI
└── tests/
    ├── __init__.py
    ├── test_inspect_pgn.py  # Tests for PGN inspector tool
    ├── test_board_encoder.py# Tests for 8x8x18 tensor & move action reversible mappings
    └── test_build_dataset.py# Tests for deduplication, ratings, labels, splits & serialization
```

---

## Data Pipeline Architecture

### 1. Board Tensor Representation (`src/data/board_encoder.py`)
Converts a `chess.Board` into an **8×8×18 `uint8` NumPy tensor**:
* **Channels 0–5:** White pieces (Pawn, Knight, Bishop, Rook, Queen, King)
* **Channels 6–11:** Black pieces (Pawn, Knight, Bishop, Rook, Queen, King)
* **Channel 12:** Active player side to move (all `1`s for White, all `0`s for Black)
* **Channels 13–16:** Castling rights (White kingside, White queenside, Black kingside, Black queenside)
* **Channel 17:** En-passant target square coordinate (set to `1` at the eligible target square)

### 2. Promotion-Aware Move Encoding
Standard non-promotion moves occupy indices `0..4095` (`from_square * 64 + to_square`). All four promotion choices (Queen, Knight, Bishop, Rook) are assigned dedicated, non-overlapping action indices in `4096..4191` (24 possible promotion trajectories per piece type):
* `4096..4119`: Queen promotions
* `4120..4143`: Knight promotions
* `4144..4167`: Bishop promotions
* `4168..4191`: Rook promotions

This structure guarantees 100% reversible, collision-free move encoding for every legal chess move.

### 3. Leakage-Safe Whole-Game Partitioning (`src/data/build_dataset.py`)
* **Deduplication:** Computes canonical SHA-256 fingerprints across normalized UCI move sequences to remove duplicate game records prior to splitting.
* **Game Filtering:** Discards unfinished games (`*`), missing/invalid ratings (`?`, `-`, non-positive), syntax errors, and short games (< `min_plies`).
* **Deterministic Splitting:** Splits **whole games** deterministically (target: 80% train, 10% val, 10% test) using MD5 hashing of the move fingerprint.
* **Zero Leakage:** Positions from the same game will never appear across multiple splits.
* **Small-Sample Behavior:** Because splitting is statistical and hash-based, very small samples (<10 games) may naturally leave minority splits (`val` or `test`) empty without corrupting hash determinism. For samples with $\ge 50$ distinct games, all three splits are reliably populated.
* **Features Extracted:**
  * **Position outcome evaluation:** Board tensor, turn, player ratings, and outcome label (`0` = Black win, `1` = Draw, `2` = White win).
  * **Move prediction:** Moving player's rating immediately prior to the move, turn, FEN, and encoded move action ID.

---

## Getting Started

### 1. Prerequisites
* Windows 10/11 (or Linux/macOS)
* Python 3.11+
* Git

### 2. Environment Setup

Create and activate a virtual environment:

```powershell
# Create virtual environment
python -m venv .venv

# Activate on Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Verify the environment:

```powershell
.\.venv\Scripts\python.exe verify_env.py
```

---

## Data Pipeline CLI Workflows

### 1. Inspect a PGN File
Inspect game counts, rating statistics, result distributions, and detect malformed records before preprocessing:

```powershell
# Basic summary of a PGN file
.\.venv\Scripts\python.exe src/data/inspect_pgn.py <path_to_pgn_file>

# Verbose output with move plies and turn details
.\.venv\Scripts\python.exe src/data/inspect_pgn.py <path_to_pgn_file> -v
```

### 2. Build and Serialize Processed Datasets
Process a local PGN file (such as a local Lichess monthly extract) into train/val/test splits:

```powershell
.\.venv\Scripts\python.exe src/data/build_dataset.py <path_to_pgn_file> --output-dir data/processed --min-plies 10
```

#### CLI Options:
* `--output-dir`, `-o`: Directory to save processed splits (default: `data/processed`).
* `--min-plies`: Minimum half-moves required per game (default: `10`).
* `--sample-stride`: Subsample stride for position evaluation (default: `1`, every ply).
* `--max-games`, `-n`: Optional limit on number of games to read.
* `--min-rating`: Optional minimum Elo filter for both players (disabled by default).
* `--max-rating-gap`: Optional maximum Elo difference between players (disabled by default).

#### Serialized Output Format:
For each split (`train`, `val`, `test`), the pipeline outputs:
1. **`<split>_positions.npz` (Compressed NumPy Archive):**
   * `tensors`: `(N, 8, 8, 18)` array of `uint8` planar bitboards.
   * `outcomes`: `(N,)` array of `int8` target labels (`0`, `1`, `2`).
   * `turns`: `(N,)` array of `int8` side to move (`1` = White, `0` = Black).
   * `white_elos`: `(N,)` array of `int16` White player ratings.
   * `black_elos`: `(N,)` array of `int16` Black player ratings.
   * `plies`: `(N,)` array of `int16` half-move indices.
   * `game_ids`: `(N,)` array of unique game IDs.
   * `fens`: `(N,)` array of board FEN strings for debugging.
2. **`<split>_moves.csv` (Move Records DataFrame):**
   * Columns: `game_id`, `ply`, `turn`, `moving_player_elo`, `move_uci`, `move_action_id`, `fen`.

---

## Running Tests

All unit tests use self-contained, synthetic in-memory fixtures. No real datasets or external files are needed:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

---

## Known Limitations & Design Assumptions

* **Instantaneous Representation:** The 18-channel board tensor captures position, turn, castling rights, and en-passant square, but does not embed halfmove clock counts or threefold repetition histories.
* **Rating Normalization:** Move prediction currently tracks raw player Elo (e.g. 1850). Before feeding to neural network embeddings, Elos should be normalized (e.g., standardized or bucketed into rating tiers).
* **Storage & Memory Consciousness:** Using compressed NPZ archives keeps tensor storage compact without introducing extra heavy C-extension dependencies like PyArrow, making the pipeline easily portable across systems.
* **Model Training Status:** Neither model architectures, loss functions, baseline benchmarks, nor training routines have been created yet.
