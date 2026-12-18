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

## Status

Early stage. Nothing to run yet.
