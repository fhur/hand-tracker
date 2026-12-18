"""Training configuration."""

from dataclasses import dataclass

# A hand is described by 21 landmarks (wrist + 4 per finger), each with (x, y, z).
NUM_LANDMARKS = 21
LANDMARK_DIMS = 3


@dataclass
class TrainConfig:
    num_classes: int = 5
    hidden_dim: int = 128
    batch_size: int = 64
    epochs: int = 10
    lr: float = 1e-3
    seed: int = 0
    num_samples: int = 2048
    checkpoint_path: str = "checkpoints/gesture_classifier.pt"
