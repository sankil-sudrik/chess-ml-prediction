"""
outcome_model.py
================
PyTorch neural network architectures for predicting chess game outcomes
(Class 0: Black win, Class 1: Draw, Class 2: White win) from an 8x8x18 planar board tensor.

Architectures:
- ChessOutcomeCNN: A compact, residual-style Convolutional Neural Network designed
  for fast and efficient training on CPU locally or accelerated on Kaggle GPU.

Input:
  Shape: (batch_size, 18, 8, 8), dtype: torch.float32
  Channels:
    0-5:   White pieces (P, N, B, R, Q, K)
    6-11:  Black pieces (P, N, B, R, Q, K)
    12:    Side to move (all 1s if White, all 0s if Black)
    13-16: Castling rights (W kingside, W queenside, B kingside, B queenside)
    17:    En-passant target square

Output:
  Shape: (batch_size, 3), logits for classes [Black win, Draw, White win]
  Probabilities via softmax:
    P(Black win) = softmax(logits)[0]
    P(Draw)      = softmax(logits)[1]
    P(White win) = softmax(logits)[2]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolution + BatchNorm + ReLU with optional skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class ChessOutcomeCNN(nn.Module):
    """
    Compact convolutional neural network for chess position outcome prediction.
    
    Structure:
    - Initial Conv (18 -> channels) with kernel 3x3, padding 1
    - num_blocks residual ConvBlocks (default 3)
    - Value Head:
      - 1x1 Conv reducing channels to 32
      - BatchNorm + ReLU
      - Flatten -> Dense (32*8*8 -> 128) -> ReLU -> Dropout
      - Dense (128 -> 3 logits)
    """

    def __init__(
        self,
        in_channels: int = 18,
        num_filters: int = 64,
        num_blocks: int = 3,
        dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_filters = num_filters
        self.num_classes = num_classes

        # Initial stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, num_filters, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_filters),
            nn.ReLU(inplace=True),
        )

        # Residual backbone
        blocks = [ConvBlock(num_filters) for _ in range(num_blocks)]
        self.backbone = nn.Sequential(*blocks)

        # Value classification head
        self.head_conv = nn.Sequential(
            nn.Conv2d(num_filters, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape (batch_size, 18, 8, 8) or (batch_size, 8, 8, 18).
        Returns:
            Logits of shape (batch_size, 3).
        """
        # If input is given in (B, 8, 8, 18) channel-last format, transpose to (B, 18, 8, 8)
        if x.dim() == 4 and x.shape[-1] == self.in_channels and x.shape[1] != self.in_channels:
            x = x.permute(0, 3, 1, 2)

        x = x.to(dtype=torch.float32)
        out = self.stem(x)
        out = self.backbone(out)
        out = self.head_conv(out)
        logits = self.classifier(out)
        return logits

    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalized probabilities over [Black win, Draw, White win]."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=-1)
