"""Models that map hand landmarks to gesture classes."""

import torch
from torch import nn

from hand_tracker.config import LANDMARK_DIMS, NUM_LANDMARKS


class GestureClassifier(nn.Module):
    """Small MLP that classifies a single frame of hand landmarks into a gesture."""

    def __init__(self, num_classes: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        in_features = NUM_LANDMARKS * LANDMARK_DIMS
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        """landmarks: (batch, NUM_LANDMARKS, LANDMARK_DIMS) -> logits: (batch, num_classes)."""
        return self.net(landmarks)
