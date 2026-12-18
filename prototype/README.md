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

## Calibrating

A second window, **hand mouse controls**, has sliders you can drag while it runs.
Keys work in either window. Your settings are saved when you quit
(`~/.config/hand-tracker/hand_mouse.json`) and loaded next time; `--reset` starts
from the defaults.

| Slider / key | What it does |
| --- | --- |
| **sensitivity** (`+` / `-`) | How far the cursor goes per hand movement. In absolute mode only the white rectangle in the preview maps to the screen, and higher sensitivity shrinks it. |
| **C** | Re-center the rectangle on where your hand is now (press with no hand visible to reset to the middle). |
| **trackpad** (`T`) | 0 = absolute: hand position is cursor position. 1 = trackpad: hand *motion* nudges the cursor, like a laptop trackpad, so you can lift-and-reposition by hiding your hand. |
| **accel** | Trackpad mode only: extra gain for fast moves, so slow moves stay precise and quick swipes cross the screen. 0 = none. |
| **smoothing** | Higher = steadier cursor when your hand is still, but more lag. Raise it if a high sensitivity makes the cursor jittery. |
| **speed response** | How quickly smoothing drops away when you move fast. Higher = less lag on fast moves. |
| **pinch** | How close thumb and index must be to click (the preview shows your live pinch value). |
| **flick** | How fast an index flick must be to double click; 0 turns it off. |

A good way to calibrate: start in absolute mode, raise sensitivity until you can
reach every screen edge with a comfortable hand movement, press C to center it,
then raise smoothing until the cursor stops shaking when you hold still. If
absolute mode never feels right, try trackpad mode with accel around 1 to 2.

The same settings can be given on the command line:

```sh
uv run prototype/hand_mouse.py --help
uv run prototype/hand_mouse.py --sensitivity 3 --smoothing 0.5 --pinch-on 0.25
uv run prototype/hand_mouse.py --camera 1      # another webcam
uv run prototype/hand_mouse.py --reset         # ignore saved settings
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
- **Linux**: pyautogui needs an X11 session (it can't move the mouse under
  Wayland) and tkinter (`sudo apt install python3-tk`).
- **Windows**: should work as is.

## What this tells us for the trained model

Everything here is hand-written rules on top of MediaPipe's landmarks. The
places where the rules feel wrong (false double clicks, pinches that don't
register, scroll pose misfires) are the gestures worth recording data for and
learning with the PyTorch model.
