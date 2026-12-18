# hand-tracker

A PyTorch deep learning project to train a model that interprets my hands as controls.

## Goal

Use a camera feed of my hands, recognize poses and gestures, and map them to control
inputs (for example: cursor movement, clicks, shortcuts, or game controls).

## Planned pieces

- **Data**: capture and label hand images or video clips for each gesture.
- **Model**: a PyTorch model that detects hand keypoints and classifies gestures.
- **Training**: scripts to train and evaluate the model.
- **Controls**: a runtime that turns predictions into input events in real time.

## Project layout

```
src/hand_tracker/
  config.py   # training config and landmark constants (21 keypoints x (x, y, z))
  data.py     # datasets (a synthetic placeholder for now)
  model.py    # GestureClassifier: landmarks -> gesture logits
  train.py    # training loop, CLI entry point `hand-tracker-train`
tests/        # pytest tests
prototype/    # standalone webcam hand mouse, no training (see prototype/README.md)
Dockerfile    # reproducible image built from uv.lock
```

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                         # create .venv and install deps from uv.lock
uv run pytest                   # run tests
uv run ruff check . && uv run ruff format .
uv run hand-tracker-train --epochs 5   # train on synthetic data, writes checkpoints/
```

Add dependencies with `uv add <package>` (or `uv add --dev <package>`) so `uv.lock` stays in sync.

## Docker

The image installs exactly what `uv.lock` pins (`uv sync --locked`).

```bash
docker build -t hand-tracker .
docker run --rm -v "$PWD/checkpoints:/app/checkpoints" hand-tracker
# GPU (Linux + NVIDIA Container Toolkit):
docker run --rm --gpus all -v "$PWD/checkpoints:/app/checkpoints" hand-tracker
```

## Status

Early stage. Training runs end to end on synthetic landmark data; real data capture comes next.

To try hand control right now without any training, run the MediaPipe-based
webcam mouse prototype on your own machine: `uv run prototype/hand_mouse.py`
(see [prototype/README.md](prototype/README.md)).
