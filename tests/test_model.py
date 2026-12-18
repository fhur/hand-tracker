import torch

from hand_tracker.config import LANDMARK_DIMS, NUM_LANDMARKS, TrainConfig
from hand_tracker.data import SyntheticGestureDataset
from hand_tracker.model import GestureClassifier
from hand_tracker.train import train


def test_model_output_shape():
    model = GestureClassifier(num_classes=4)
    x = torch.randn(8, NUM_LANDMARKS, LANDMARK_DIMS)
    assert model(x).shape == (8, 4)


def test_dataset_item_shape():
    ds = SyntheticGestureDataset(num_samples=10, num_classes=3)
    x, y = ds[0]
    assert x.shape == (NUM_LANDMARKS, LANDMARK_DIMS)
    assert 0 <= y.item() < 3


def test_training_learns_synthetic_gestures(tmp_path):
    cfg = TrainConfig(epochs=3, num_samples=512, checkpoint_path=str(tmp_path / "model.pt"))
    assert train(cfg) > 0.9
    assert (tmp_path / "model.pt").exists()
