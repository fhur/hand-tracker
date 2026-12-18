# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mediapipe>=0.10.20",
#     "opencv-python>=4.9",
#     "numpy>=1.26",
#     "pyautogui>=0.9.54",
#     "certifi",
# ]
# ///
"""Webcam hand mouse: a quick prototype, no training involved.

OpenCV reads the webcam, MediaPipe's hand landmarker finds 21 points per hand,
and pyautogui drives the real mouse. Gestures:

  move           the point between thumb tip and index tip drives the cursor
  pinch          thumb + index together: press the left button; hold to drag or draw
  middle pinch   thumb + middle finger together: right click
  finger flick   a fast downward tap of the index finger: double click
  scroll         index + middle up, ring + pinky curled: move the hand up or down
  zoom           pinch with both hands, then spread or close them: Ctrl + scroll

Keys in the preview window (click it first so it has focus): SPACE turns mouse
control on or off (it starts OFF, shown by a red border), Q or ESC quits.
pyautogui's fail-safe stays on: slam the cursor into a screen corner to abort.

Run it with:  uv run prototype/hand_mouse.py
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path.home() / ".cache" / "hand-tracker" / "hand_landmarker.task"

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]  # fmt: skip


# --------------------------------------------------------------------------- #
# Smoothing
# --------------------------------------------------------------------------- #
class OneEuroFilter:
    """Speed-adaptive low-pass filter (Casiez et al. 2012).

    Slow movements get heavy smoothing (no jitter when you hold still), fast
    movements get little smoothing (no lag when you swipe).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x = self._dx = self._t = None

    def __call__(self, x: Sequence[float], t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x
        dt = max(t - self._t, 1e-3)
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x


# --------------------------------------------------------------------------- #
# Hand geometry
# --------------------------------------------------------------------------- #
@dataclass
class Hand:
    """Landmarks of one hand, in normalized image coordinates (already mirrored)."""

    pts: np.ndarray  # (21, 2)
    label: str  # "Left" or "Right", as seen by the user

    @property
    def size(self) -> float:
        # Wrist to middle knuckle: stable under pinching and finger motion.
        return float(np.linalg.norm(self.pts[WRIST] - self.pts[MIDDLE_MCP])) or 1e-6

    def dist(self, a: int, b: int) -> float:
        """Distance between two landmarks, in hand sizes (so it ignores camera distance)."""
        return float(np.linalg.norm(self.pts[a] - self.pts[b])) / self.size

    def extended(self, tip: int, pip: int) -> bool:
        # A finger is extended when its tip is farther from the wrist than its middle joint.
        w = self.pts[WRIST]
        return np.linalg.norm(self.pts[tip] - w) > np.linalg.norm(self.pts[pip] - w) * 1.1

    @property
    def pinch_point(self) -> np.ndarray:
        return (self.pts[THUMB_TIP] + self.pts[INDEX_TIP]) / 2

    @property
    def is_scroll_pose(self) -> bool:
        return (
            self.extended(INDEX_TIP, INDEX_PIP)
            and self.extended(MIDDLE_TIP, MIDDLE_PIP)
            and not self.extended(RING_TIP, RING_PIP)
            and not self.extended(PINKY_TIP, PINKY_PIP)
        )


class Hysteresis:
    """A boolean that turns on below `on` and off above `off`, so it never flickers."""

    def __init__(self, on: float, off: float):
        self.on, self.off, self.state = on, off, False

    def update(self, value: float) -> bool:
        if self.state and value > self.off:
            self.state = False
        elif not self.state and value < self.on:
            self.state = True
        return self.state


# --------------------------------------------------------------------------- #
# Mouse output
# --------------------------------------------------------------------------- #
class Mouse(Protocol):
    def size(self) -> tuple[int, int]: ...
    def move(self, x: int, y: int) -> None: ...
    def down(self) -> None: ...
    def up(self) -> None: ...
    def right_click(self) -> None: ...
    def double_click(self, x: int, y: int) -> None: ...
    def scroll(self, clicks: int) -> None: ...
    def zoom(self, clicks: int) -> None: ...


def _terminal_app() -> str:
    """Best guess at the app macOS will ask about: the terminal this script runs in."""
    names = {
        "iTerm.app": "iTerm",
        "Apple_Terminal": "Terminal",
        "vscode": "Visual Studio Code (or Cursor)",
        "WezTerm": "WezTerm",
        "ghostty": "Ghostty",
        "WarpTerminal": "Warp",
    }
    prog = os.environ.get("TERM_PROGRAM", "")
    return names.get(prog, prog or "your terminal app")


def check_mouse_permission() -> None:
    """On macOS, exit with a clear message unless we're allowed to control the mouse.

    Without the Accessibility permission macOS silently drops every synthetic mouse
    event: no error, the cursor just doesn't move.
    """
    if sys.platform != "darwin":
        return
    cg = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )
    allowed = None
    try:  # macOS 10.15+: the exact permission needed to post mouse events
        cg.CGPreflightPostEventAccess.restype = ctypes.c_bool
        allowed = cg.CGPreflightPostEventAccess()
    except AttributeError:
        pass
    if allowed is None:
        cg.AXIsProcessTrusted.restype = ctypes.c_bool
        allowed = cg.AXIsProcessTrusted()
    if allowed:
        return
    try:  # adds the app to the list in System Settings and may show the system prompt
        cg.CGRequestPostEventAccess.restype = ctypes.c_bool
        cg.CGRequestPostEventAccess()
    except AttributeError:
        pass
    app = _terminal_app()
    raise SystemExit(
        f"""
macOS is not letting this script control the mouse, so the cursor would not move.

Fix:
  1. Open System Settings > Privacy & Security > Accessibility.
  2. Turn on "{app}". If it is already on, select it, remove it with "-", and add it
     again with "+" (macOS keeps a stale entry after app updates).
  3. Quit {app} completely (Cmd+Q) and open it again; the permission only applies
     to newly started apps.
  4. Run this script again.

(Python itself never shows up in that list when run from a terminal: macOS asks
about the terminal app that started it.)
"""
    )


class PyAutoGuiMouse:
    def __init__(self, zoom_key: str):
        import pyautogui  # imported here: it needs a real display at import time

        pyautogui.PAUSE = 0  # no built-in delay after each call; we run every frame
        pyautogui.FAILSAFE = True
        self.g = pyautogui
        self.zoom_key = zoom_key
        self.misses = 0  # moves in a row where the cursor did not end up where we sent it
        self.stuck = False

    def check_moved(self, x: int, y: int) -> None:
        """Notice when the OS silently ignores our moves (e.g. a missing permission)."""
        cx, cy = self.g.position()
        if abs(cx - x) > 3 or abs(cy - y) > 3:
            self.misses += 1
        else:
            self.misses, self.stuck = 0, False
        if self.misses == 30 and not self.stuck:
            self.stuck = True
            print(
                "WARNING: the cursor is not following the moves this script sends. "
                "The OS is probably blocking mouse control; on macOS check "
                "System Settings > Privacy & Security > Accessibility.",
                file=sys.stderr,
            )

    def size(self) -> tuple[int, int]:
        w, h = self.g.size()
        return int(w), int(h)

    def move(self, x: int, y: int) -> None:
        self.g.moveTo(x, y, _pause=False)
        self.check_moved(x, y)

    def down(self) -> None:
        self.g.mouseDown()

    def up(self) -> None:
        self.g.mouseUp()

    def right_click(self) -> None:
        self.g.rightClick()

    def double_click(self, x: int, y: int) -> None:
        self.g.doubleClick(x, y)

    def scroll(self, clicks: int) -> None:
        self.g.scroll(clicks)

    def zoom(self, clicks: int) -> None:
        self.g.keyDown(self.zoom_key)
        try:
            self.g.scroll(clicks)
        finally:
            self.g.keyUp(self.zoom_key)


# --------------------------------------------------------------------------- #
# Gesture logic
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    margin: float = 0.15  # ignore this fraction of the frame on each side
    pinch_on: float = 0.30  # thumb-index distance, in hand sizes, to press
    pinch_off: float = 0.45  # ...and to release
    flick_speed: float = 6.0  # index tip speed (hand sizes / second) that counts as a flick
    flick_cooldown: float = 0.6  # seconds between two flick double clicks
    scroll_gain: float = 40.0  # scroll clicks per hand size of vertical movement
    zoom_gain: float = 30.0  # zoom clicks per unit of change in the distance between hands
    min_cutoff: float = 1.0  # One Euro filter: smoothing at rest (lower = smoother)
    beta: float = 0.02  # One Euro filter: how quickly smoothing drops with speed


@dataclass
class GestureController:
    mouse: Mouse
    cfg: Config = field(default_factory=Config)
    enabled: bool = False

    def __post_init__(self) -> None:
        self.screen_w, self.screen_h = self.mouse.size()
        self.filter = OneEuroFilter(self.cfg.min_cutoff, self.cfg.beta)
        self.pinch = Hysteresis(self.cfg.pinch_on, self.cfg.pinch_off)
        self.middle_pinch = Hysteresis(self.cfg.pinch_on, self.cfg.pinch_off)
        self.button_down = False
        self.mode = "idle"
        self.cursor = (self.screen_w // 2, self.screen_h // 2)
        self.history: deque[tuple[float, tuple[int, int]]] = deque(maxlen=30)
        self.prev_tip: tuple[float, float] | None = None  # (t, tip y relative to knuckle)
        self.flick_speed = 0.0
        self.last_flick = -math.inf
        self.scroll_anchor: float | None = None
        self.scroll_rest = 0.0
        self.zoom_anchor: float | None = None
        self.zoom_rest = 0.0

    # -- helpers ------------------------------------------------------------ #
    def _to_screen(self, p: np.ndarray) -> np.ndarray:
        m = self.cfg.margin
        x = np.clip((p[0] - m) / (1 - 2 * m), 0, 1) * (self.screen_w - 1)
        y = np.clip((p[1] - m) / (1 - 2 * m), 0, 1) * (self.screen_h - 1)
        return np.array([x, y])

    def _release(self) -> None:
        if self.button_down:
            self.mouse.up()
            self.button_down = False

    def _cursor_at(self, t: float, ago: float) -> tuple[int, int]:
        for ts, pos in reversed(self.history):
            if t - ts >= ago:
                return pos
        return self.history[0][1] if self.history else self.cursor

    def set_enabled(self, on: bool) -> None:
        if not on:
            self._release()
        self.enabled = on

    # -- main entry point --------------------------------------------------- #
    def update(self, hands: list[Hand], t: float) -> str:
        """Feed one frame's hands; returns a short description of the current mode."""
        if not hands:
            self._release()
            self.filter.reset()
            self.prev_tip = None
            self.scroll_anchor = self.zoom_anchor = None
            self.mode = "no hand"
            return self.mode

        # Two pinching hands: zoom by spreading them apart.
        if len(hands) >= 2:
            a, b = hands[0], hands[1]
            if (
                a.dist(THUMB_TIP, INDEX_TIP) < self.cfg.pinch_on
                and b.dist(THUMB_TIP, INDEX_TIP) < self.cfg.pinch_on
            ):
                self._release()
                d = float(np.linalg.norm(a.pinch_point - b.pinch_point))
                if self.zoom_anchor is None:
                    self.zoom_anchor, self.zoom_rest = d, 0.0
                steps = (d - self.zoom_anchor) * self.cfg.zoom_gain + self.zoom_rest
                clicks = int(steps)
                if clicks and self.enabled:
                    self.mouse.zoom(clicks)
                self.zoom_rest = steps - clicks
                self.zoom_anchor = d
                self.mode = "zoom"
                return self.mode
        self.zoom_anchor = None

        # Otherwise the right hand drives (fall back to whichever hand we see).
        hand = next((h for h in hands if h.label == "Right"), hands[0])

        # Scroll pose: freeze the cursor, vertical hand motion scrolls.
        if hand.is_scroll_pose and not self.button_down:
            y = float(hand.pts[MIDDLE_MCP][1]) / hand.size
            if self.scroll_anchor is None:
                self.scroll_anchor, self.scroll_rest = y, 0.0
            steps = (self.scroll_anchor - y) * self.cfg.scroll_gain + self.scroll_rest
            clicks = int(steps)
            if clicks and self.enabled:
                self.mouse.scroll(clicks)
            self.scroll_rest = steps - clicks
            self.scroll_anchor = y
            self.mode = "scroll"
            self.prev_tip = None
            return self.mode
        self.scroll_anchor = None

        # Cursor.
        target = self._to_screen(hand.pinch_point)
        x, y = self.filter(target, t)
        self.cursor = (int(x), int(y))
        self.history.append((t, self.cursor))
        if self.enabled:
            self.mouse.move(*self.cursor)

        # Left button: thumb-index pinch, held for drag / draw.
        pinched = self.pinch.update(hand.dist(THUMB_TIP, INDEX_TIP))
        if pinched and not self.button_down:
            if self.enabled:
                self.mouse.down()
                self.button_down = True
        elif not pinched:
            self._release()

        # Right click: thumb-middle pinch (edge triggered).
        was_middle = self.middle_pinch.state
        middle = self.middle_pinch.update(hand.dist(THUMB_TIP, MIDDLE_TIP))
        if middle and not was_middle and not pinched and self.enabled:
            self.mouse.right_click()

        # Double click: a fast downward flick of the index tip relative to its knuckle,
        # so moving the whole hand fast does not count.
        rel = float(hand.pts[INDEX_TIP][1] - hand.pts[INDEX_MCP][1]) / hand.size
        self.flick_speed = 0.0
        if self.prev_tip is not None:
            dt = max(t - self.prev_tip[0], 1e-3)
            self.flick_speed = (rel - self.prev_tip[1]) / dt
        self.prev_tip = (t, rel)
        if (
            not pinched
            and self.flick_speed > self.cfg.flick_speed
            and t - self.last_flick > self.cfg.flick_cooldown
        ):
            self.last_flick = t
            # Click where the cursor was just before the flick dragged it along.
            pos = self._cursor_at(t, 0.15)
            if self.enabled:
                self.mouse.double_click(*pos)
            self.mode = "double click"
            return self.mode

        self.mode = "drag" if pinched else "move"
        return self.mode


# --------------------------------------------------------------------------- #
# Camera + landmarker loop
# --------------------------------------------------------------------------- #
def _download(url: str, dest: Path) -> None:
    """Download with certifi's CA bundle, falling back to curl (which uses the OS store).

    python.org builds of Python on macOS ship without CA certificates, so a plain
    urllib download fails with CERTIFICATE_VERIFY_FAILED there.
    """
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        return
    except OSError as e:  # URLError and SSL errors are OSErrors
        err = e
    if shutil.which("curl"):
        if subprocess.run(["curl", "-fsSL", "-o", str(dest), url]).returncode == 0:
            return
    raise SystemExit(
        f"Could not download the hand model ({err}).\n"
        f"Download it yourself and run again:\n"
        f'  mkdir -p "{dest.parent}" && curl -fL -o "{MODEL_PATH}" {url}'
    )


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model to {path} ...")
        tmp = path.with_suffix(".part")
        _download(MODEL_URL, tmp)
        tmp.rename(path)
    return path


def make_landmarker(num_hands: int = 2):
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect(landmarker, rgb: np.ndarray, timestamp_ms: int) -> list[Hand]:
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, timestamp_ms)
    hands = []
    for lms, handed in zip(result.hand_landmarks, result.handedness, strict=True):
        pts = np.array([[lm.x, lm.y] for lm in lms])
        # The frame is mirrored before detection, so MediaPipe's handedness already
        # matches the user's real hand.
        hands.append(Hand(pts=pts, label=handed[0].category_name))
    return hands


def draw(frame: np.ndarray, hands: list[Hand], ctl: GestureController, fps: float) -> None:
    h, w = frame.shape[:2]
    m = ctl.cfg.margin
    stuck = getattr(ctl.mouse, "stuck", False)
    if not ctl.enabled:
        border, banner = (0, 0, 255), "MOUSE CONTROL OFF - press SPACE"
    elif stuck:
        border, banner = (0, 165, 255), "ON, BUT CURSOR NOT MOVING - check permissions"
    else:
        border, banner = (0, 200, 0), "MOUSE CONTROL ON - SPACE to stop"
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border, 12)
    (tw, _), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    scale = min(0.9, 0.9 * (w - 60) / tw)  # shrink to fit narrow frames
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    bx, by = (w - tw) // 2, h - 30
    cv2.rectangle(frame, (bx - 10, by - th - 10), (bx + tw + 10, by + 10), border, -1)
    cv2.putText(frame, banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    cv2.rectangle(
        frame, (int(m * w), int(m * h)), (int((1 - m) * w), int((1 - m) * h)), (80, 80, 80), 1
    )
    for hand in hands:
        px = (hand.pts * [w, h]).astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(px[a]), tuple(px[b]), (0, 200, 0), 2)
        for p in px:
            cv2.circle(frame, tuple(p), 3, (0, 255, 255), -1)
        pp = (hand.pinch_point * [w, h]).astype(int)
        color = (0, 0, 255) if ctl.button_down else (255, 128, 0)
        cv2.circle(frame, tuple(pp), 8, color, 2)
    lines = [
        f"mode: {ctl.mode}",
        f"flick speed: {ctl.flick_speed:+.1f} (fires > {ctl.cfg.flick_speed})",
        f"fps: {fps:.0f}",
    ]
    if hands:
        lines.insert(
            1, f"pinch: {hands[0].dist(THUMB_TIP, INDEX_TIP):.2f} (press < {ctl.cfg.pinch_on})"
        )
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(
            frame, text, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )


def parse_args() -> argparse.Namespace:
    d = Config()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument(
        "--margin", type=float, default=d.margin, help="frame border to ignore, 0 to 0.4"
    )
    p.add_argument("--pinch-on", type=float, default=d.pinch_on)
    p.add_argument("--pinch-off", type=float, default=d.pinch_off)
    p.add_argument(
        "--flick-speed", type=float, default=d.flick_speed, help="0 disables flick double click"
    )
    p.add_argument("--scroll-gain", type=float, default=d.scroll_gain)
    p.add_argument("--zoom-gain", type=float, default=d.zoom_gain)
    p.add_argument(
        "--smoothing", type=float, default=d.min_cutoff, help="lower = smoother but laggier"
    )
    p.add_argument(
        "--zoom-key",
        default="ctrl",
        help="key held while scrolling to zoom (use 'command' on macOS)",
    )
    p.add_argument("--enabled", action="store_true", help="start with mouse control on")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        margin=args.margin,
        pinch_on=args.pinch_on,
        pinch_off=args.pinch_off,
        flick_speed=args.flick_speed if args.flick_speed > 0 else math.inf,
        scroll_gain=args.scroll_gain,
        zoom_gain=args.zoom_gain,
        min_cutoff=args.smoothing,
    )
    check_mouse_permission()
    ctl = GestureController(PyAutoGuiMouse(args.zoom_key), cfg, enabled=args.enabled)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    landmarker = make_landmarker()
    print(
        "Mouse control is OFF. Click the preview window, then press SPACE to turn it on "
        "(SPACE again to turn it off, Q to quit)."
        if not ctl.enabled
        else "Mouse control is ON. SPACE in the preview window turns it off, Q quits."
    )
    t0 = time.monotonic()
    last_ts = -1
    fps = 0.0
    prev = t0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera returned no frame, stopping.")
                break
            frame = cv2.flip(frame, 1)  # mirror, so moving right moves the cursor right
            now = time.monotonic()
            ts = max(int((now - t0) * 1000), last_ts + 1)  # VIDEO mode needs increasing timestamps
            last_ts = ts
            hands = detect(landmarker, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ts)
            ctl.update(hands, now)

            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-3)
            prev = now
            draw(frame, hands, ctl, fps)
            cv2.imshow("hand mouse", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                ctl.set_enabled(not ctl.enabled)
                print(f"Mouse control {'ON' if ctl.enabled else 'OFF'}")
    finally:
        ctl.set_enabled(False)
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
