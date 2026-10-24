# Chess ML Predictor

An incremental machine learning project to model chess outcomes, rating-conditioned player moves, and interactive gameplay.

---

## Project Goals (Planned Roadmap)

1. **Position Evaluation:** Predict White win, draw, and Black win probabilities directly from board representations.
2. **Move Prediction:** Predict likely legal moves conditioned on player rating tiers from historical rated games.
3. **Playable Web Interface:** Deliver a responsive, two-player chess interface with live ML evaluations and move recommendations.

> **Current Status:** Foundation established (data pipeline stage 1, PGN validation tooling, test suite, and environment configuration). Machine learning models, training scripts, and web UI are scheduled for subsequent stages.

---

## Directory Structure

```text
chess-ml-predictor/
├── .gitignore               # Windows, Python, dataset, and weight exclusions
├── requirements.txt         # Pinned reproducible dependencies
├── verify_env.py            # Environment & dependency sanity checker
├── data/                    # (Ignored in Git) Local dataset storage
│   ├── raw/                 # Downloaded raw PGN samples
│   └── processed/           # Filtered / transformed datasets
├── notebooks/               # Exploratory data analysis and experiments
├── src/
│   ├── __init__.py
│   └── data/
│       ├── __init__.py
│       └── inspect_pgn.py   # CLI & utility to inspect and validate PGN files
└── tests/
    ├── __init__.py
    └── test_inspect_pgn.py  # Self-contained unit tests (using dynamic fixtures)
```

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

## PGN Inspector CLI

The project includes a robust PGN inspection tool to analyze datasets before training:

```powershell
# Basic summary of a PGN file
.\.venv\Scripts\python.exe src/data/inspect_pgn.py <path_to_pgn_file>

# Verbose output with move plies and turn details
.\.venv\Scripts\python.exe src/data/inspect_pgn.py <path_to_pgn_file> -v
```

### Features:
* **Ratings:** Extracts White and Black Elo ratings safely. Missing or non-numeric values are excluded from averages (never replaced with `0`).
* **Move Accounting:** Reports both plies (individual half-moves) and full turns (e.g. 5 plies = 2.5 turns ending on White).
* **Game Results:** Distinguishes completed results (`1-0`, `0-1`, `1/2-1/2`) from undetermined/unfinished games (`*`).
* **Fault Tolerance:** Catches corrupted moves and header parse anomalies per game without terminating the scan.

---

## Running Tests

All unit tests use self-contained in-memory / temporary fixtures and do not depend on external datasets:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```
