# Chess ML Predictor — Experiment Log

This directory tracks reproducible experiment runs, hyperparameter configurations, metrics, and training artifacts.

---

## Log Table

| Run ID | Date | Purpose | Dataset Source / Splits | Model Architecture | Device | Validation | Notes / Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 0** | 2026-10-25 | Synthetic Pipeline Validation | Synthetic PGN (60 games: 46 train / 8 val / 6 test)<br>Positions: 460 train / 80 val / 60 test | None (No model trained) | CPU | N/A | Pipeline validation only; no model trained; no predictive accuracy measured. |
| **Run 1** | N/A | First GRU, warm-started | chess-ml-chunks, 215 files per split | GRU (375203 weights) | Kaggle T4 | Combined loss 3.2914, result accuracy 61.82% | run_warm_20ep; move top-1 10.84% |
| **Run 2** | N/A | Add piece-location branch | chess-ml-chunks, 215 files per split | GRU + spatial 32x3 (513114 weights) | Kaggle T4 | Combined loss 2.2090, result accuracy 62.12% | run_spatial_3ep; from run 1; 10 files per epoch; move top-1 36.52% |
| **Run 3** | N/A | More games per epoch | chess-ml-chunks, 215 files per split | GRU + spatial 32x3 (513114 weights) | Kaggle T4 | Combined loss 2.1620, result accuracy 61.79% | run_spatial_40files; from run 2; 40 files per epoch; move top-1 38.11% |
| **Run 4** | N/A | Lower learning rate | chess-ml-chunks, 215 files per split | GRU + spatial 32x3 (513114 weights) | Kaggle T4 | Combined loss 2.1074, result accuracy 63.54% | run_spatial_lowlr; from run 3; 60 files per epoch; move top-1 40.03% |
| **Run 5** | N/A | Bigger branch (EloSight) | chess-ml-chunks, 215 files per split | GRU + spatial 96x6 (1487130 weights) | Kaggle T4 | Combined loss 1.9464, result accuracy 63.68% | run_big_a then run_big_b; from run 1; 60 then 61 files per epoch; move top-1 46.60%; final test on 100000 positions: result 63.59% and move top-1 46.75% |

---

## Run Details

### Run 0: Synthetic Pipeline Validation
* **Date:** 2026-10-25
* **Goal:** Verify end-to-end data processing, PGN parsing, board tensor encoding `(8, 8, 18)`, promotion-aware move action mapping (4192 IDs), deterministic whole-game splitting (80/10/10 target), and compressed NPZ/CSV serialization.
* **Input Data:** 60 synthetic legal chess games generated in memory.
* **Dataset Splits:**
  * **Train:** 46 games (460 positions, 460 move examples)
  * **Validation:** 8 games (80 positions, 80 move examples)
  * **Test:** 6 games (60 positions, 60 move examples)
* **Results / Findings:**
  * Zero position leakage across splits (`train`, `val`, and `test` game IDs strictly disjoint).
  * 100% reversible promotion move encoding with no collisions between promotions and standard pawn moves.
  * Compressed `.npz` and `.csv` round-trip serialization validated.
* **Status:** **Pipeline validation only.** No machine learning model was trained, and no predictive accuracy was measured.

---

## Experiment Tracking Standard

For each training run (starting with Run 1), the following artifacts will be recorded in an isolated run directory (e.g. `experiments/run_<id>/`):
1. `config.json` — Exact hyperparameter settings, random seed, architecture details, batch size, learning rate.
2. `metrics.csv` — Epoch-by-epoch record of `train_loss`, `val_loss`, `val_accuracy`, and `val_log_loss`.
3. `training_curves.png` — Plot of training vs. validation loss and accuracy over epochs.
4. `best_model.pt` — Checkpoint saved based on the lowest validation loss (excluded from Git).
5. `notes.md` — Narrative summary of findings, runtime hardware (CPU or Kaggle GPU), and observations.

> **Crucial Rule:** The final test set (`test_positions.npz`) is **strictly reserved** for final unbiased evaluation of the selected model. It is never used during training, hyperparameter tuning, or validation-based model selection.
