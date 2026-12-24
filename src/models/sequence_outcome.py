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

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import chess
from src.data.board_encoder import decode_move, NUM_MOVE_ACTIONS


class _ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection; keeps the 8x8 layout."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(x + self.bn2(self.conv2(y)))


class SpatialBranch(nn.Module):
    """Extra branch that knows which square every piece stands on.

    The original stem averages the whole board, which discards piece locations.
    This branch reads the last two boards of the window, never averages over
    squares, and returns corrections that are added to the original logits.

    The last layer of each output starts at zero, so a freshly added branch
    leaves the predictions of already trained weights unchanged.
    """

    # current + previous board, then mover Elo, opponent Elo, Elo difference
    IN_CHANNELS = 18 * 2 + 3

    def __init__(self, channels: int = 32, blocks: int = 3, move_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Conv2d(self.IN_CHANNELS, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[_ResidualBlock(channels) for _ in range(blocks)])
        # Outcome: 8 channels on each of the 64 squares
        self.outcome = nn.Sequential(
            nn.Conv2d(channels, 8, 1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(8 * 64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
        )
        # Move: score(from, to) = <from-square vector, to-square vector>
        self.move_from = nn.Conv2d(channels, move_dim, 1)
        self.move_to = nn.Conv2d(channels, move_dim, 1)
        # Promotions: 4 pieces x 3 directions, read from the pawn's square
        self.promotion = nn.Conv2d(channels, 12, 1)
        self.move_scale = move_dim ** -0.5

        for layer in (self.outcome[-1], self.move_to, self.promotion):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _move_logits(self, feat: torch.Tensor, white_to_move: torch.Tensor) -> torch.Tensor:
        """Score all 4192 actions in the order used by ``encode_move``."""
        # Tensor row 0 is rank 8, but square 0 is a1: flip rows before flattening.
        q = self.move_from(feat).flip(2).flatten(2)         # (B, D, 64)
        k = self.move_to(feat).flip(2).flatten(2)           # (B, D, 64)
        normal = torch.bmm(q.transpose(1, 2), k) * self.move_scale  # (B, from, to)

        # White promotes from rank 7 (row 1), Black from rank 2 (row 6).
        promo = self.promotion(feat)                        # (B, 12, 8, 8)
        promo = torch.where(white_to_move.view(-1, 1, 1), promo[:, :, 1], promo[:, :, 6])
        # action = 4096 + piece * 24 + file * 3 + direction
        promo = promo.view(-1, 4, 3, 8).permute(0, 1, 3, 2)
        return torch.cat([normal.flatten(1), promo.flatten(1)], dim=1)

    def forward(
        self, positions: torch.Tensor, white_elo: torch.Tensor, black_elo: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        current = positions[:, -1]
        previous = positions[:, -2] if positions.size(1) > 1 else current
        boards = torch.cat([current, previous], dim=-1).permute(0, 3, 1, 2).float()

        white_to_move = current[:, 0, 0, 12] > 0
        white, black = white_elo.float(), black_elo.float()
        mover = torch.where(white_to_move, white, black)
        opponent = torch.where(white_to_move, black, white)
        elo = torch.stack(
            [(mover - 1500) / 500, (opponent - 1500) / 500, (mover - opponent) / 400], dim=1
        )
        elo = elo[:, :, None, None].expand(-1, -1, 8, 8)

        feat = self.blocks(self.input(torch.cat([boards, elo], dim=1)))
        return self.outcome(feat), self._move_logits(feat, white_to_move)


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
    spatial_branch: bool, default False
        Add ``SpatialBranch``, which keeps piece locations, to both outputs.
    spatial_channels, spatial_blocks: int, default 32 and 3
        Size of the spatial branch. Three blocks already see the whole board.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        gru_hidden: int = 128,
        mlp_hidden: int = 64,
        dropout: float = 0.3,
        rating_scale: float = 1000.0,
        num_move_actions: int = 4192,
        spatial_branch: bool = False,
        spatial_channels: int = 32,
        spatial_blocks: int = 3,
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
        self.spatial = (
            SpatialBranch(spatial_channels, spatial_blocks, dropout=dropout) if spatial_branch else None
        )

    @classmethod
    def for_state_dict(cls, state: Dict[str, torch.Tensor]) -> "SequenceOutcomeModel":
        """Build an untrained model whose spatial branch matches saved weights."""
        first = state.get("spatial.input.0.weight")
        if first is None:
            return cls()
        blocks = sum(k.startswith("spatial.blocks.") and k.endswith(".conv1.weight") for k in state)
        return cls(spatial_branch=True, spatial_channels=first.shape[0], spatial_blocks=blocks)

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
        if self.spatial is not None:
            extra_outcome, extra_move = self.spatial(positions, white_elo, black_elo)
            logits_outcome = logits_outcome + extra_outcome
            logits_move = logits_move + extra_move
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

