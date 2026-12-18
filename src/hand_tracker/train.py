"""Train the gesture classifier."""

import argparse
from dataclasses import fields
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from hand_tracker.config import TrainConfig
from hand_tracker.data import SyntheticGestureDataset
from hand_tracker.model import GestureClassifier


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(device)).argmax(dim=1)
            correct += (preds == y.to(device)).sum().item()
            total += len(y)
    return correct / max(total, 1)


def train(cfg: TrainConfig) -> float:
    """Train a model and return its validation accuracy."""
    torch.manual_seed(cfg.seed)
    device = get_device()

    dataset = SyntheticGestureDataset(cfg.num_samples, cfg.num_classes, seed=cfg.seed)
    n_val = len(dataset) // 5
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)

    model = GestureClassifier(cfg.num_classes, cfg.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    val_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch:3d}  loss {total_loss / len(train_ds):.4f}  val_acc {val_acc:.3f}")

    path = Path(cfg.checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": vars(cfg)}, path)
    print(f"saved checkpoint to {path} (device: {device})")
    return val_acc


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        parser.add_argument(
            f"--{f.name.replace('_', '-')}",
            type=type(getattr(defaults, f.name)),
            default=getattr(defaults, f.name),
        )
    return TrainConfig(**vars(parser.parse_args(argv)))


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
