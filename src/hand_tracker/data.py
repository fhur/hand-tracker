"""Datasets of hand landmarks and gesture labels."""

import torch
from torch.utils.data import Dataset

from hand_tracker.config import LANDMARK_DIMS, NUM_LANDMARKS


class SyntheticGestureDataset(Dataset):
    """Random landmark clusters, one per gesture class.

    A placeholder until real recordings exist, so the training loop can run end to end.
    """

    def __init__(self, num_samples: int, num_classes: int, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        centers = torch.rand(num_classes, NUM_LANDMARKS, LANDMARK_DIMS, generator=g)
        self.labels = torch.randint(0, num_classes, (num_samples,), generator=g)
        noise = 0.05 * torch.randn(num_samples, NUM_LANDMARKS, LANDMARK_DIMS, generator=g)
        self.landmarks = centers[self.labels] + noise

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.landmarks[idx], self.labels[idx]
