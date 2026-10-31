# Chess ML Predictor

An incremental machine learning project to model chess outcomes, rating-conditioned player moves, and interactive gameplay.

---

## Project Goals (Planned Roadmap)

1. **Position Evaluation:** Predict White win, draw, and Black win probabilities directly from board representations.
2. **Move Prediction:** Predict likely legal moves conditioned on player rating tiers from historical rated games.
3. **Playable Web Interface:** Deliver a responsive, two-player chess interface with live ML evaluations and move recommendations.

> **Current Status:**
> - Data pipeline (board tensor encoding, move action mapping, leakage-safe dataset splitting, NPZ/CSV serialization) is fully implemented and tested.
> - Outcome model architecture (`ChessOutcomeCNN`), reproducible training pipeline (`src/models/train_outcome.py`), experiment logging, and a Kaggle GPU training notebook (`notebooks/kaggle_outcome_model_training.ipynb`) have been established and tested with synthetic fixtures.
>
> **Important Note:** Real-dataset model training, baseline evaluation benchmarks, and web application development have **not** started yet. Run 0 recorded in `experiments/` is a synthetic pipeline validation run only, not a predictive accuracy result.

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
├── experiments/             # Experiment logs, configs, and training curves
│   ├── README.md            # Experiment log details and Run 0 record
│   └── experiment_log.csv   # Structured tabular log of training runs
├── notebooks/               # Exploratory notebooks & GPU training guides
│   └── kaggle_outcome_model_training.ipynb # Kaggle GPU training notebook
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── inspect_pgn.py   # CLI tool to inspect and validate PGN headers & moves
│   │   ├── board_encoder.py # 8x8x18 uint8 tensor & 4192 promotion-aware move encoder
│   │   └── build_dataset.py # Game filter, move deduplication, split & serialization CLI
│   └── models/
│       ├── __init__.py
│       ├── outcome_model.py # ChessOutcomeCNN PyTorch neural network
│       └── train_outcome.py # Reproducible training script with validation tracking
└── tests/
    ├── __init__.py
    ├── test_inspect_pgn.py  # Tests for PGN inspector tool
    ├── test_board_encoder.py# Tests for 8x8x18 tensor & move action reversible mappings
    ├── test_build_dataset.py# Tests for deduplication, ratings, labels, splits & serialization
    └── test_outcome_model.py# Tests for CNN shapes, probabilities, dataset loading & test isolation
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

## Outcome Model Architecture (`src/models/outcome_model.py`)

`ChessOutcomeCNN` is a compact residual convolutional neural network designed for predicting chess position outcomes:
* **Input Shape:** `(Batch, 18, 8, 8)` float32 planar bitboards.
* **Backbone:** Initial $3 \times 3$ convolution stem (64 filters) followed by 3 residual `ConvBlock` modules with batch normalization and ReLU activations.
* **Value Head:** $1 \times 1$ convolution reducing features to 32 channels, flattened into a dense hidden layer (128 units, dropout $p=0.2$) and outputting 3 raw class logits:
  * Class 0: Black win
  * Class 1: Draw
  * Class 2: White win
* **Loss Function:** PyTorch `nn.CrossEntropyLoss` (multinomial logistic loss).
* **Optimizer:** AdamW with configurable learning rate and weight decay.

---

## Local & Kaggle Training Workflows

### 1. Local Training Command
Once preprocessed datasets are generated (`train_positions.npz` and `val_positions.npz`):

```powershell
.\.venv\Scripts\python.exe src/models/train_outcome.py `
    --train-data data/processed/train_positions.npz `
    --val-data data/processed/val_positions.npz `
    --output-dir experiments/run_01_outcome_cnn `
    --epochs 10 `
    --batch-size 64 `
    --lr 0.001 `
    --seed 42
```

The script automatically selects GPU if CUDA is available, or falls back to CPU.
Generated artifacts in the output directory:
* `best_model.pt` — Best model checkpoint (saved on lowest validation loss).
* `config.json` — Hyperparameters, seed, and data paths.
* `metrics.csv` — Epoch-by-epoch loss, accuracy, and log loss.
* `training_curve.png` — Plot of train vs. validation loss and accuracy.
* `notes.md` — Execution narrative and timestamp.

> **Strict Isolation Guarantee:** The training script never loads, references, or evaluates `test_positions.npz`.

### 2. Kaggle GPU Training Workflow
To train on Kaggle's free GPU accelerators (NVIDIA T4 x2 or P100):
1. Open [`notebooks/kaggle_outcome_model_training.ipynb`](file:///c:/Users/Lenovo%207/Downloads/chess-ml-predictor/notebooks/kaggle_outcome_model_training.ipynb) on Kaggle.
2. In notebook settings, enable **Accelerator -> GPU T4 x2** and **Internet -> On**.
3. Upload your preprocessed `.npz` dataset as a Kaggle dataset (e.g. `chess-processed-dataset`).
4. Run the notebook. It clones the GitHub repository, installs dependencies, runs the repository's `train_outcome.py` directly, and outputs plots and metric summaries.
5. Download the output directory (`experiments/kaggle_outcome_cnn_run/`) and place the lightweight result files (`metrics.csv`, `config.json`, `notes.md`, `training_curve.png`) into `experiments/` in the local repository.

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
* **Model Training Status:** The model architecture and training scripts are tested and verified on synthetic fixtures. No real-data training or model performance evaluation has been executed yet.
