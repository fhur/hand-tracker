# Webcam hand mouse (prototype)

A single script that turns your webcam into a mouse, to try the whole idea out
before training anything. OpenCV reads the camera, MediaPipe's pretrained hand
landmarker finds 21 points per hand, and pyautogui moves the real cursor.

It needs a real webcam and a real display, so run it on your own machine.

## Run it

With [uv](https://docs.astral.sh/uv/) (dependencies are declared inside the
script, so this works on its own, separate from the main project):

```sh
uv run prototype/hand_mouse.py
```

Or with pip:

```sh
pip install mediapipe opencv-python numpy pyautogui
python prototype/hand_mouse.py
```

The first run downloads the hand model (about 8 MB) to
`~/.cache/hand-tracker/hand_landmarker.task`.

A preview window opens with your hand drawn on it. Mouse control starts **off**,
shown by a red border and a "MOUSE CONTROL OFF" banner. Click the preview window
so it has keyboard focus, then press **space** to turn control on (green border)
or off again; **q** or **esc** quits. If control is on but the OS is ignoring the
script's mouse moves, the border turns orange and a warning is printed. If things go wrong, push the cursor into a screen corner, which makes
pyautogui abort.

## Gestures

| Gesture | Action |
| --- | --- |
| Move your hand | The point between thumb tip and index tip moves the cursor |
| Pinch thumb and index | Left button down; hold and move to drag or draw, open to release |
| Two quick pinches | Double click (the OS sees two clicks) |
| Fast downward flick of the index finger | Double click, at where the cursor was just before the flick |
| Pinch thumb and middle finger | Right click |
| Index and middle up, ring and pinky curled | Scroll: the cursor freezes and moving your hand up or down scrolls |
| Pinch with both hands, then spread or close them | Zoom (Ctrl + scroll, or `--zoom-key command` on macOS) |

Only the inner part of the camera frame (the grey rectangle) maps to the screen,
so you can reach the edges without your hand leaving the frame. Cursor motion
goes through a One Euro filter: still hands are smoothed heavily so the cursor
doesn't jitter, fast moves are barely smoothed so they don't lag.

## Tuning

The preview shows the live pinch distance and flick speed, so you can see what
your hand produces and adjust:

```sh
uv run prototype/hand_mouse.py --help
uv run prototype/hand_mouse.py --pinch-on 0.25 --pinch-off 0.4   # pinch must be tighter
uv run prototype/hand_mouse.py --flick-speed 8                    # flick must be faster
uv run prototype/hand_mouse.py --flick-speed 0                    # no flick double click
uv run prototype/hand_mouse.py --smoothing 0.5                    # smoother, more lag
uv run prototype/hand_mouse.py --margin 0.25                      # smaller hand area
uv run prototype/hand_mouse.py --camera 1                         # another webcam
```

## Platform notes

- **macOS**: your terminal app (iTerm, Terminal, VS Code...) needs two
  permissions in System Settings > Privacy & Security: **Camera**, or the preview
  stays black, and **Accessibility**, or macOS silently ignores the mouse moves.
  The script checks Accessibility at startup and exits with step-by-step
  instructions if it's missing. After granting it, quit the terminal with Cmd+Q
  and reopen it. Use `--zoom-key command` for zoom in most apps.
- **Model download**: it uses certifi's certificates (python.org Python on macOS
  has none by default) and falls back to `curl`.
- **Linux**: pyautogui needs an X11 session; it can't move the mouse under
  Wayland.
- **Windows**: should work as is.

## What this tells us for the trained model

Everything here is hand-written rules on top of MediaPipe's landmarks. The
places where the rules feel wrong (false double clicks, pinches that don't
register, scroll pose misfires) are the gestures worth recording data for and
learning with the PyTorch model.
