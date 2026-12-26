# EloSight: predicting human chess moves and results

EloSight looks at the last 8 positions of a chess game and both players' ratings, and predicts:

1. **The next move** a human is likely to play (4,192 possible move classes).
2. **The result of the game**: White wins, draw, or Black wins.

It is a small PyTorch model (1.49 million weights, CNN + GRU) trained on Kaggle GPUs. The training split holds about 187 million positions.

## Final results

Scored **once** on the untouched test split (100,000 positions), after all model choices were made on validation data.

| | Test | Validation |
|---|---|---|
| Move: exact move predicted (top-1) | **46.8%** | 46.6% |
| Move: played move in the top 5 | **84.5%** | 84.2% |
| Result accuracy (win / draw / loss) | **63.6%** | 63.7% |
| Result log loss (lower is better) | **0.765** | 0.761 |

With illegal moves removed, test move accuracy is 47.0% (top-1) and 85.0% (top 5).

**Result accuracy by stage of the game (test)**

| Half-moves played | "Higher rating wins" | EloSight |
|---|---|---|
| Up to 20 | 56.4% | **58.2%** |
| 21 to 60 | 56.1% | **64.2%** |
| More than 60 | 49.9% | **67.4%** |
| All | 54.6% | **63.6%** |

**Move accuracy by rating of the player to move (test, legal moves only)**

| Below 1200 | 1200–1599 | 1600–1999 | 2000+ |
|---|---|---|---|
| 44.7% | 47.2% | 47.3% | 46.3% |

## How the model got there

All rows use the same 20,000 validation positions.

| Model | Move top-1 | Result accuracy | Result log loss |
|---|---|---|---|
| Most common result | – | 47.6% | 0.888 |
| Ratings only (logistic regression) | – | 55.5% | 0.852 |
| Ratings + piece counts (boosted trees) | – | 62.3% | 0.779 |
| First GRU, 20 epochs | 10.8% | 61.8% | 0.778 |
| + piece locations (small branch) | 36.5% | 62.1% | 0.780 |
| + more games per epoch (40 files instead of 10) | 38.1% | 61.8% | 0.773 |
| + 10× lower learning rate, 60 files per epoch | 40.0% | 63.5% | 0.765 |
| **EloSight** (bigger branch, same recipe) | **46.6%** | **63.7%** | **0.761** |

What each step taught:

- **The first model could not see where pieces stood.** It averaged the whole board after one convolution. Two positions with the same pieces, one with a queen that could be captured and one without, gave identical outputs. More data and more epochs could not fix that.
- **Adding a branch that keeps all 64 squares** raised move accuracy from 10.8% to 36.5% in 3 epochs, but did not help result prediction.
- **A simple baseline was needed to see the real problem.** Ratings plus piece counts scored as well as the neural network on results. The network was also seeing few different games: some epochs had about 39,000 games with 47 positions from each, and all positions of a game share one result.
- **More games per epoch and a lower learning rate** made result prediction beat that baseline.
- **A bigger branch** gave the last large gain on moves.

## Model

Code: `src/models/sequence_outcome.py`

- **Input:** 8 positions as 8×8×18 boards (pieces, side to move, castling rights, en passant) and both ratings.
- **Sequence part:** one convolution per board, then a GRU over the 8 positions.
- **Spatial branch:** a residual CNN (96 channels, 6 blocks) over the current and previous board plus rating features seen from the player to move. It never averages over squares.
- **Move output:** each from-square is scored against each to-square, with separate scores for promotions.
- **Result output:** three classes.
- The two parts are added together. The branch starts at zero, so it could be added to an already trained model without changing its predictions.

## Data

- Whole games are assigned to train / validation / test (80 / 10 / 10) by a hash of their moves, so positions from one game never end up in two splits.
- Duplicate games, unfinished games and games without ratings are removed.
- Positions are stored in 215 compressed files per split and streamed, so training fits in Kaggle's memory.
- The next move is derived from consecutive positions.

The final weights are in `models/elosight.pt` (6 MB). The dataset is too large for this repository.

## Setup and tests

```bash
pip install -r requirements.txt psutil pytest
python -m pytest tests
```

The 165 tests use small synthetic data. GPU tests need a GPU to be meaningful.

## Training

`train.json` and `val.json` are manifests of the form `{"chunks": ["path/to/train_positions.npz", ...]}`.

Stage 1, normal learning rate:

```bash
python -m src.models.train_sequence --train_npz train.json --val_npz val.json \
  --spatial_branch --spatial_channels 96 --spatial_blocks 6 \
  --epochs 6 --lr 0.001 --train_sample_frac 0.01 --train_chunks_per_epoch 60 \
  --val_max_windows 20000 --num_workers 2 --output_dir runs/stage1
```

Stage 2, 10× lower learning rate:

```bash
python -m src.models.train_sequence --train_npz train.json --val_npz val.json \
  --spatial_branch --spatial_channels 96 --spatial_blocks 6 \
  --init_weights runs/stage1/best_checkpoint.pt \
  --epochs 3 --lr 0.0001 --train_sample_frac 0.01 --train_chunks_per_epoch 61 \
  --val_max_windows 20000 --num_workers 2 --output_dir runs/stage2
```

For EloSight, stage 1 also started from the first GRU's weights (`--init_weights`). Both stages together took about 4 hours on a Kaggle T4.

## Comparing models

```bash
python scripts/compare_checkpoints.py --val_npz val.json \
  --checkpoints first=first.pt final=runs/stage2/best_checkpoint.pt
python scripts/outcome_baselines.py --train_npz train.json --val_npz val.json
```

`compare_checkpoints.py` refuses test files unless `--final_test` is given, which allows exactly one finished model.

## Using the model

The window must end with the **current** position, and needs at least 8 positions.

```python
import chess, numpy as np, torch
from src.data.board_encoder import board_to_tensor
from src.models.sequence_outcome import SequenceOutcomeModel

state = torch.load("models/elosight.pt", map_location="cpu")["model_state_dict"]
model = SequenceOutcomeModel.for_state_dict(state)
model.load_state_dict(state)
model.eval()

board = chess.Board()
positions = [board_to_tensor(board)]
for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4"]:
    board.push_san(san)
    positions.append(board_to_tensor(board))

window = torch.from_numpy(np.stack(positions[-8:]))[None]
white, black = torch.tensor([1500.0]), torch.tensor([1500.0])

for move, prob in model.predict_next_move(window, white, black, board, top_k=5)[0]:
    print(board.san(move), f"{prob:.0%}")

with torch.no_grad():
    black_win, draw, white_win = model(window, white, black)[0].softmax(1)[0].tolist()
print(f"White {white_win:.0%}  Draw {draw:.0%}  Black {black_win:.0%}")
```

## Limitations

- **Draws are rarely predicted:** only 5.9% of drawn games are caught on the test split.
- **Result prediction has a ceiling.** Many games are decided by later mistakes that no position can show.
- **It predicts human moves, not best moves.** It is not a chess engine.
- **It does not know individual players,** only their ratings.
- It needs 8 consecutive positions, so it cannot predict the first few moves of a game.
- Clock times, the halfmove clock and repetition history are not part of the input.
- Many choices were made on the same validation positions, which is why the test score is the number to quote.
- The starting weights came from an earlier, smaller training run on separately prepared data. The overlap between that data and the test split was not measured.

## Repository layout

```text
src/data/        PGN and CSV loading, board and move encoding, dataset building
src/models/      models, streaming dataset, training scripts
scripts/         model comparison, simple baselines, data audit
tests/           unit and smoke tests
models/          final EloSight weights
results/         final test score, validation comparisons, training history
experiments/     experiment log
notebooks/       Kaggle notebooks (start with project_journey.ipynb)
```
