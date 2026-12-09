# -*- coding: utf-8 -*-
"""
sequence_outcome.py
===================
GRU‑based sequence model for predicting the *final* outcome of a chess game
from a fixed‑length chronological window of board positions.

The model follows the same data‑loading conventions as the existing CNN
baseline (see ``src/models/outcome_model.py``) but operates on *sequences*
instead of independent positions.

Key design points
-----------------
* Input tensor shape (batch, seq_len, 8, 8, 18) – ``uint8`` board planes.
* Player rating features (white_elo, black_elo) are concatenated to the per‑
  timestep embedding before the GRU.
* The GRU processes the chronological order; no padding is used because the
  ``SequenceDataset`` only yields *full* windows.
* The final hidden state is concatenated with the (scaled) Elo features and
  fed to a small MLP head that outputs logits for the three outcome classes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import chess
from src.data.board_encoder import decode_move, NUM_MOVE_ACTIONS


class SequenceOutcomeModel(nn.Module):
    """GRU‑based multi-task predictor: outcome + next‑move.

    Parameters
    ----------
    embed_dim: int, default 64
        Number of channels produced by the CNN stem for each board.
    gru_hidden: int, default 128
        Hidden size of the GRU layer.
    mlp_hidden: int, default 64
        Hidden size of the final MLP head.
    dropout: float, default 0.3
        Dropout applied to MLP heads.
    rating_scale: float, default 1000.0
        Elo values are divided by this constant to keep them in a small range.
    num_move_actions: int, default 4192
        Number of discrete move action classes (standard + promotion moves).
    """

    def __init__(
        self,
        embed_dim: int = 64,
        gru_hidden: int = 128,
        mlp_hidden: int = 64,
        dropout: float = 0.3,
        rating_scale: float = 1000.0,
        num_move_actions: int = 4192,
    ) -> None:
        super().__init__()
        # ---- CNN stem (identical to a single ConvBlock without residual) ----
        self.stem = nn.Sequential(
            nn.Conv2d(18, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        # ---- GRU over the sequence ----
        self.gru = nn.GRU(
            input_size=embed_dim + 2,  # embedding + (white_elo, black_elo)
            hidden_size=gru_hidden,
            batch_first=True,
        )
        # ---- MLP head for outcome prediction ----
        self.head = nn.Sequential(
            nn.Linear(gru_hidden + 2, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(mlp_hidden, 3),  # logits for 3 outcome classes
        )
        # ---- MLP head for next‑move prediction ----
        self.move_head = nn.Sequential(
            nn.Linear(gru_hidden + 2, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(mlp_hidden, num_move_actions),  # logits for 4192 move actions
        )
        self.rating_scale = rating_scale
        self.num_move_actions = num_move_actions

    # ---------------------------------------------------------------------
    def _embed_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Convert raw board tensors to a per‑timestep embedding.

        Parameters
        ----------
        positions: torch.Tensor of shape (B, S, 8, 8, 18) dtype uint8
        Returns
        -------
        torch.Tensor of shape (B, S, embed_dim) dtype float32
        """
        B, S = positions.shape[:2]
        # reshape to (B*S, 18, 8, 8) and cast to float
        x = positions.view(B * S, 8, 8, 18).permute(0, 3, 1, 2).float()
        x = self.stem(x)                         # (B*S, embed_dim, 8, 8)
        x = x.mean(dim=[2, 3])                   # global avg pool → (B*S, embed_dim)
        return x.view(B, S, -1)                  # (B, S, embed_dim)

    # ---------------------------------------------------------------------
    def forward(
        self,
        positions: torch.Tensor,          # (B, S, 8, 8, 18) uint8
        white_elo: torch.Tensor,          # (B,) int/float
        black_elo: torch.Tensor,          # (B,) int/float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute logits for both outcome and next‑move heads.

        Returns
        -------
        logits_outcome: torch.Tensor of shape (B, 3) – raw outcome logits.
        logits_move:  torch.Tensor of shape (B, 4192) – raw move-action logits.
        """
        embed = self._embed_positions(positions)   # (B, S, embed_dim)
        # Normalise and broadcast rating features
        ratings = torch.stack([white_elo, black_elo], dim=1).float() / self.rating_scale
        ratings_exp = ratings.unsqueeze(1).expand(-1, embed.size(1), -1)
        gru_input = torch.cat([embed, ratings_exp], dim=2)   # (B, S, embed+2)
        _, hidden = self.gru(gru_input)                     # hidden: (1, B, gru_hidden)
        hidden = hidden.squeeze(0)                          # (B, gru_hidden)
        out = torch.cat([hidden, ratings], dim=1)           # (B, gru_hidden+2)
        logits_outcome = self.head(out)                     # (B, 3)
        logits_move = self.move_head(out)                   # (B, num_move_actions)
        return logits_outcome, logits_move

    def predict_next_move(
        self,
        positions: torch.Tensor,          # (B, S, 8, 8, 18) uint8
        white_elo: torch.Tensor,          # (B,) int/float
        black_elo: torch.Tensor,          # (B,) int/float
        current_board: chess.Board,       # Current board state (for legal move masking)
        top_k: int = 5,
    ) -> List[List[Tuple[chess.Move, float]]]:
        """
        Predict next move(s) with legal-move masking.

        Parameters
        ----------
        positions: torch.Tensor of shape (B, S, 8, 8, 18)
        white_elo, black_elo: rating tensors
        current_board: chess.Board for the position AFTER the window (position S)
        top_k: number of top legal moves to return per batch item

        Returns
        -------
        List of length B, each containing up to top_k tuples of (move, probability)
        """
        self.eval()
        with torch.no_grad():
            logits_outcome, logits_move = self.forward(positions, white_elo, black_elo)
            # logits_move: (B, num_move_actions)
            probs = torch.softmax(logits_move, dim=-1)  # (B, 4192)

            results = []
            for b in range(probs.shape[0]):
                # Get top-k candidates from model
                topk_probs, topk_indices = torch.topk(probs[b], min(top_k * 3, NUM_MOVE_ACTIONS))
                topk_probs = topk_probs.cpu().numpy()
                topk_indices = topk_indices.cpu().numpy()

                # Filter for legal moves
                legal_moves = []
                for prob, action_id in zip(topk_probs, topk_indices):
                    try:
                        move = decode_move(int(action_id), turn=current_board.turn)
                        if move in current_board.legal_moves:
                            legal_moves.append((move, float(prob)))
                        if len(legal_moves) >= top_k:
                            break
                    except Exception:
                        continue

                # If no legal moves found in top-k, fall back to any legal move with max prob
                if not legal_moves:
                    # Scan all moves for legal ones
                    for prob, action_id in zip(probs[b].cpu().numpy(), range(NUM_MOVE_ACTIONS)):
                        try:
                            move = decode_move(action_id, turn=current_board.turn)
                            if move in current_board.legal_moves:
                                legal_moves.append((move, float(prob)))
                                break
                        except Exception:
                            continue

                results.append(legal_moves)

            return results

