"""
AI Virtual Mouse - control the computer's mouse with hand gestures
(MediaPipe Hand Landmarker + OpenCV)

How it works:
    1. The webcam image is mirrored and passed to MediaPipe's Hand Landmarker,
       which finds 21 landmarks on the hand (wrist, knuckles, finger joints
       and finger tips).
    2. From those landmarks we work out which fingers are raised and how close
       the finger tips are to each other (relative to the hand's size, so it
       works near or far from the camera).
    3. A gesture engine turns that into mouse actions:

       Gesture                                   Action
       ----------------------------------------  ---------------------------
       Index finger up                           move the cursor
       Quick pinch: thumb + index tip            left click (twice = double click)
       Hold the thumb + index pinch              drag (hold the button down)
       Pinch thumb + middle finger tip           right click
       Pinch thumb + ring finger tip             double click
       Index + middle fingers up (V), move hand  scroll up / down
       Fist                                      pause (nothing happens)

    4. The index finger tip is mapped from a box in the middle of the camera
       view to the whole screen, smoothed so it doesn't shake, and PyAutoGUI
       moves and clicks the real mouse.

Safety:
    The app starts PAUSED. Press F9 (anywhere) to start or pause mouse control,
    and Esc (anywhere) to quit. PyAutoGUI's fail-safe also works: push the real
    mouse into a screen corner to stop. --dry-run shows everything without
    touching the real mouse.

Usage:
    python virtual_mouse.py              control the mouse
    python virtual_mouse.py --dry-run    test mode: show gestures, don't move the mouse
"""

import argparse
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# MediaPipe only imports TensorFlow (if installed) to build its documentation.
# A broken TensorFlow install would stop MediaPipe from loading, so skip it.
_blocked_tf = "tensorflow" not in sys.modules
if _blocked_tf:
    sys.modules["tensorflow"] = None
import mediapipe as mp                                    # noqa: E402
from mediapipe.tasks import python as mp_tasks            # noqa: E402
from mediapipe.tasks.python import vision                 # noqa: E402
if _blocked_tf:
    del sys.modules["tensorflow"]

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"
MODEL_FILE = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

# 21 hand landmarks: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, RING_TIP = 0, 4, 5, 8, 9, 12, 16
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}  # (PIP, tip)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

# Gesture tuning (distances are relative to the hand's size)
PINCH_ON, PINCH_OFF = 0.22, 0.32     # hysteresis: start / end of a pinch
DRAG_AFTER = 0.40                    # seconds a pinch must be held to start a drag
ACTIVE_BOX = (0.15, 0.12, 0.85, 0.65)  # part of the camera view mapped to the screen
SCROLL_STEP = 0.035                  # hand movement (fraction of view) per scroll notch

WHITE, DARK = (255, 255, 255), (30, 30, 30)
GREEN, ORANGE, RED, BLUE, GREY = (90, 210, 90), (0, 165, 255), (60, 60, 230), (230, 150, 50), (150, 150, 150)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def model_path():
    path = MODEL_DIR / MODEL_FILE
    if path.exists() and path.stat().st_size > 1_000_000:
        return str(path)
    MODEL_DIR.mkdir(exist_ok=True)
    print(f"Downloading {MODEL_FILE} from Google (first run only)...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f"Could not download the model: {e}\nGet it from {MODEL_URL} into {MODEL_DIR}")
    print(f"  saved {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
    return str(path)


class quiet_native_logs:
    """Temporarily silence messages MediaPipe's C++ engine prints to the console."""

    def __enter__(self):
        try:
            sys.stderr.flush()
            self.saved, self.null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
            os.dup2(self.null, 2)
        except OSError:
            self.saved = None
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            os.dup2(self.saved, 2)
            os.close(self.saved)
            os.close(self.null)


def create_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    with quiet_native_logs():
        return vision.HandLandmarker.create_from_options(options)


# --------------------------------------------------------------------------
# Mouse control with PyAutoGUI
# --------------------------------------------------------------------------
class MouseController:
    """Moves and clicks the real mouse through PyAutoGUI. In dry-run (test)
    mode the actions are only recorded, so nothing on screen is touched."""

    EDGE = 2          # keep the cursor 2 px from the screen edge (see FAILSAFE below)

    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.log = []                            # actions, for the on-screen display
        self.user32 = None
        if sys.platform == "win32":
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)  # real screen pixels
            except Exception:
                pass
            self.user32 = ctypes.windll.user32   # only used for the F9 / Esc hotkeys
        try:
            import pyautogui
        except ImportError:
            sys.exit("PyAutoGUI is needed: pip install pyautogui")
        pyautogui.PAUSE = 0          # no built-in 0.1 s delay after every call
        pyautogui.FAILSAFE = True    # slam the real mouse into a corner = emergency stop
        self.gui = pyautogui
        self.screen = tuple(pyautogui.size())

    def _do(self, name, action):
        self.log.append(name)
        if not self.dry_run:
            action()

    def move(self, x, y):
        if self.dry_run:
            return
        w, h = self.screen
        x = min(max(int(x), self.EDGE), w - 1 - self.EDGE)   # our own moves never
        y = min(max(int(y), self.EDGE), h - 1 - self.EDGE)   # trigger the failsafe
        self.gui.moveTo(x, y)

    def left_down(self):
        self._do("left button down", self.gui.mouseDown)

    def left_up(self):
        self._do("left button up", self.gui.mouseUp)

    def left_click(self):
        self._do("left click", self.gui.click)

    def double_click(self):
        self._do("double click", self.gui.doubleClick)

    def right_click(self):
        self._do("right click", self.gui.rightClick)

    def scroll(self, notches):
        word = "up" if notches > 0 else "down"
        self._do(f"scroll {word} x{abs(notches)}", lambda: self.gui.scroll(notches * 120))

    def key_pressed(self, vk):
        """True if a key is pressed anywhere (Windows), even if our window isn't focused."""
        return bool(self.user32 and self.user32.GetAsyncKeyState(vk) & 0x8000)


# --------------------------------------------------------------------------
# Hand geometry
# --------------------------------------------------------------------------
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(lm):
    return max(dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def fingers_up(lm):
    """A finger counts as raised when its tip is clearly above its middle joint."""
    margin = 0.08 * hand_size(lm)
    return {name: lm[tip][1] < lm[pip][1] - margin for name, (pip, tip) in FINGERS.items()}


def pinch_ratio(lm, a, b):
    return dist(lm[a], lm[b]) / hand_size(lm)


# --------------------------------------------------------------------------
# Gesture engine: landmarks -> mouse actions
# --------------------------------------------------------------------------
class GestureEngine:
    def __init__(self, mouse, box=ACTIVE_BOX):
        self.mouse, self.box = mouse, box
        self.cursor = None                       # smoothed cursor position (screen px)
        self.left_pinch = self.right_pinch = self.ring_pinch = self.dragging = False
        self.pinch_start = 0.0
        self.drag_offset = (0.0, 0.0)
        self.scroll_anchor = None
        self.label = "No hand"

    def to_screen(self, point):
        x0, y0, x1, y1 = self.box
        w, h = self.mouse.screen
        nx = min(max((point[0] - x0) / (x1 - x0), 0.0), 1.0)
        ny = min(max((point[1] - y0) / (y1 - y0), 0.0), 1.0)
        return nx * (w - 1), ny * (h - 1)

    def move_cursor(self, target):
        """Adaptive smoothing: small (shaky) moves are damped, big moves are fast."""
        if self.cursor is None:
            self.cursor = target
        else:
            d = dist(target, self.cursor)
            alpha = min(1.0, max(0.18, d / 160))
            self.cursor = (self.cursor[0] + alpha * (target[0] - self.cursor[0]),
                           self.cursor[1] + alpha * (target[1] - self.cursor[1]))
        self.mouse.move(*self.cursor)

    def release_all(self):
        if self.dragging:
            self.mouse.left_up()
        self.left_pinch = self.right_pinch = self.ring_pinch = self.dragging = False
        self.scroll_anchor = None

    def update(self, lm, now):
        """lm: 21 (x, y) points in the mirrored image (0-1). Returns the gesture label."""
        if lm is None:
            self.release_all()
            self.label = "No hand"
            return self.label
        up = fingers_up(lm)
        left_d = pinch_ratio(lm, THUMB_TIP, INDEX_TIP)
        right_d = pinch_ratio(lm, THUMB_TIP, MIDDLE_TIP)
        ring_d = pinch_ratio(lm, THUMB_TIP, RING_TIP)
        pinch_point = ((lm[THUMB_TIP][0] + lm[INDEX_TIP][0]) / 2,
                       (lm[THUMB_TIP][1] + lm[INDEX_TIP][1]) / 2)

        # ---- left pinch: click (quick) or drag (held) ----------------------
        if not self.left_pinch and left_d < PINCH_ON and not (self.right_pinch or self.ring_pinch):
            self.left_pinch, self.pinch_start = True, now
        if self.left_pinch:
            if left_d > PINCH_OFF:                            # pinch released
                if self.dragging:
                    self.mouse.left_up()
                    self.label = "Drag released"
                else:
                    self.mouse.left_click()
                    self.label = "Left click"
                self.left_pinch = self.dragging = False
                return self.label
            if not self.dragging and now - self.pinch_start >= DRAG_AFTER:
                self.dragging = True
                self.mouse.left_down()
                target = self.to_screen(pinch_point)
                cur = self.cursor or target
                self.drag_offset = (cur[0] - target[0], cur[1] - target[1])
            if self.dragging:                                 # follow the pinch
                tx, ty = self.to_screen(pinch_point)
                self.move_cursor((tx + self.drag_offset[0], ty + self.drag_offset[1]))
                self.label = "Dragging"
            else:
                self.label = "Pinch (release = click, hold = drag)"
            return self.label                                 # cursor frozen while clicking

        # ---- right click: thumb + middle pinch -------------------------------
        # ---- double click: thumb + ring pinch ---------------------------------
        # (if the thumb is near both, the closer fingertip decides)
        if self.right_pinch:
            if right_d > PINCH_OFF:
                self.right_pinch = False
            else:
                self.label = "Right click"
                return self.label
        if self.ring_pinch:
            if ring_d > PINCH_OFF:
                self.ring_pinch = False
            else:
                self.label = "Double click"
                return self.label
        if min(right_d, ring_d) < PINCH_ON:
            if right_d <= ring_d:
                self.right_pinch = True
                self.mouse.right_click()
                self.label = "Right click"
            else:
                self.ring_pinch = True
                self.mouse.double_click()
                self.label = "Double click"
            return self.label

        # ---- scroll: index + middle up (V shape) ----------------------------
        if up["index"] and up["middle"] and not up["ring"] and not up["pinky"]:
            y = (lm[INDEX_TIP][1] + lm[MIDDLE_TIP][1]) / 2
            if self.scroll_anchor is None:
                self.scroll_anchor = y
            steps = int((self.scroll_anchor - y) / SCROLL_STEP)   # hand up -> scroll up
            if steps:
                self.mouse.scroll(steps)
                self.scroll_anchor -= steps * SCROLL_STEP
                self.label = f"Scroll {'up' if steps > 0 else 'down'}"
            else:
                self.label = "Scroll mode (move hand up/down)"
            return self.label
        self.scroll_anchor = None

        # ---- move: index up -------------------------------------------------
        if up["index"] and not up["middle"]:
            self.move_cursor(self.to_screen(lm[INDEX_TIP]))
            self.label = "Moving cursor"
        elif not any(up.values()):
            self.label = "Fist - paused"
        else:
            self.label = "Open hand - no action"
        return self.label


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def put_text(img, text, org, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, DARK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw(frame, lm, engine, active, dry_run, fps, recent):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = engine.box
    cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)),
                  GREEN if active else GREY, 2)
    put_text(frame, "control area", (int(x0 * w) + 6, int(y1 * h) - 8), 0.45,
             GREEN if active else GREY)
    if lm is not None:
        pts = [(int(x * w), int(y * h)) for x, y in lm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], WHITE, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            color = ORANGE if i in (4, 8, 12, 16, 20) else BLUE
            cv2.circle(frame, p, 6 if i in (4, 8, 12) else 4, color, -1, cv2.LINE_AA)
        pinch_col = GREEN if engine.left_pinch else (
            RED if engine.right_pinch else (ORANGE if engine.ring_pinch else GREY))
        cv2.line(frame, pts[THUMB_TIP], pts[INDEX_TIP], pinch_col, 1, cv2.LINE_AA)
        if engine.left_pinch or engine.right_pinch or engine.ring_pinch:
            tip = INDEX_TIP if engine.left_pinch else (
                MIDDLE_TIP if engine.right_pinch else RING_TIP)
            mid = ((pts[THUMB_TIP][0] + pts[tip][0]) // 2, (pts[THUMB_TIP][1] + pts[tip][1]) // 2)
            cv2.circle(frame, mid, 14, pinch_col, 3, cv2.LINE_AA)

    status = ("TEST MODE - mouse not moved" if dry_run else
              "ACTIVE - controlling the mouse" if active else "PAUSED - press F9 to start")
    put_text(frame, status, (10, 28), 0.65, GREEN if active else ORANGE, 2)
    put_text(frame, f"Gesture: {engine.label}", (10, 56), 0.6)
    put_text(frame, f"Hand landmarks: {21 if lm is not None else 0}  |  {fps:.0f} FPS",
             (10, 82), 0.5)
    for k, (text, _) in enumerate(reversed(recent)):
        put_text(frame, text, (10, 108 + k * 20), 0.5, GREEN)
    help_lines = ["Index up: move   Thumb+index: click (hold = drag)",
                  "Thumb+middle: right click   Thumb+ring: double click",
                  "Two fingers up: scroll   Fist: pause   F9: start/pause   Esc: quit"]
    for k, text in enumerate(help_lines):
        put_text(frame, text, (10, h - 60 + k * 20), 0.45, (220, 220, 220))
    return frame


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def run(camera=0, dry_run=False):
    mouse = MouseController(dry_run)
    engine = GestureEngine(mouse)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open webcam {camera}. Try --camera 1.")
    window = "AI Virtual Mouse"
    cv2.namedWindow(window)
    cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)   # stay visible while you work
    active = dry_run                                         # real mode starts paused
    f9_was_down = False
    recent = []                                              # (action text, time)
    fps, last, start = 0.0, time.perf_counter(), time.perf_counter()
    print(f"Screen {mouse.screen[0]}x{mouse.screen[1]}. "
          + ("TEST MODE: the mouse won't move." if dry_run else
             "Starts PAUSED: press F9 to start/pause mouse control. Esc quits."))

    with create_landmarker() as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the webcam feed.")
                break
            frame = cv2.flip(frame, 1)                       # mirror: move right = cursor right
            now = time.perf_counter()
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            result = landmarker.detect_for_video(image, int((now - start) * 1000))
            lm = [(p.x, p.y) for p in result.hand_landmarks[0]] if result.hand_landmarks else None

            f9_down = mouse.key_pressed(0x78)                # F9, works from any window
            if f9_down and not f9_was_down and not dry_run:
                active = not active
                engine.release_all()
                print("Mouse control", "ON" if active else "PAUSED")
            f9_was_down = f9_down

            mouse.log.clear()
            if active:
                try:
                    engine.update(lm, now)
                except mouse.gui.FailSafeException:
                    print("PyAutoGUI fail-safe: the mouse was pushed into a screen corner. "
                          "Stopping.")
                    break
            else:
                engine.label = "No hand" if lm is None else "(paused)"
            recent = [(t, ts) for t, ts in recent if now - ts < 1.5][-3:]
            for action in mouse.log:
                recent.append((action, now))
                if dry_run:
                    print("  action:", action)

            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            cv2.imshow(window, draw(frame, lm, engine, active, dry_run, fps, recent))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or mouse.key_pressed(0x1B) or \
                    cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("p") and not dry_run:
                active = not active
                engine.release_all()
    engine.release_all()                                     # never leave the button held
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Control the mouse with hand gestures")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--dry-run", action="store_true",
                        help="test mode: detect gestures but don't move or click the mouse")
    args = parser.parse_args()
    run(args.camera, args.dry_run)


if __name__ == "__main__":
    main()
