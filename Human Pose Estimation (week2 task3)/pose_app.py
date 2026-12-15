"""
Human Pose Estimation (MediaPipe Pose + OpenCV)

What it does:
    - Detects a person's body posture in a photo, a video file or the live
      webcam using MediaPipe Pose (33 body landmarks per person).
    - Reports the joint coordinates of the key points: shoulders, elbows,
      wrists, hips and knees (pixels), and can save every frame's coordinates
      to a CSV file.
    - Measures 8 joint angles (elbows, shoulders, hips, knees) and tracks them
      across video frames, with a live graph of their history.
    - Classifies the overall posture (Standing, Sitting / squatting, Arms
      raised, T-pose, Lying down, ...).
    - Draws the connected skeleton over the video in real time.

Usage:
    python pose_app.py                          live webcam
    python pose_app.py --image person.jpg       photo -> person_result.jpg
    python pose_app.py --video clip.mp4         video file
    python pose_app.py --video clip.mp4 --save out.mp4 --csv joints.csv
    python pose_app.py --csv joints.csv         webcam, also log coordinates

Keys (webcam / video):  q = quit   s = save snapshot   space = pause
"""

import argparse
import csv
import math
import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# Hide MediaPipe's internal start-up log messages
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
MODEL_FILE = "pose_landmarker_full.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

# MediaPipe Pose landmark indices ("left" = the person's own left side)
KEY_POINTS = [
    ("L shoulder", 11), ("R shoulder", 12), ("L elbow", 13), ("R elbow", 14),
    ("L wrist", 15), ("R wrist", 16), ("L hip", 23), ("R hip", 24),
    ("L knee", 25), ("R knee", 26),
]
# Joint angle = angle at the middle point, between the two outer points
ANGLES = {
    "L elbow": (11, 13, 15), "R elbow": (12, 14, 16),
    "L shoulder": (13, 11, 23), "R shoulder": (14, 12, 24),
    "L hip": (11, 23, 25), "R hip": (12, 24, 26),
    "L knee": (23, 25, 27), "R knee": (24, 26, 28),
}
HISTORY_JOINTS = ["L elbow", "R elbow", "L knee", "R knee"]
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),          # arms
    (11, 23), (12, 24), (23, 24),                              # torso
    (23, 25), (25, 27), (24, 26), (26, 28),                    # legs
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),  # feet
    (15, 17), (15, 19), (15, 21), (17, 19),                    # left hand
    (16, 18), (16, 20), (16, 22), (18, 20),                    # right hand
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),  # face
]
VISIBLE = 0.5            # minimum landmark visibility to trust a point

WHITE, DARK, GREY = (255, 255, 255), (30, 30, 30), (110, 110, 110)
LEFT_COLOR, RIGHT_COLOR, MID_COLOR = (255, 170, 60), (60, 160, 255), (220, 220, 220)
HISTORY_COLORS = {"L elbow": (255, 170, 60), "R elbow": (60, 160, 255),
                  "L knee": (120, 220, 120), "R knee": (200, 120, 230)}
PANEL_W = 300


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
    """Temporarily silence messages that MediaPipe's C++ engine prints
    straight to the console (model loading info and warnings)."""

    def __enter__(self):
        try:
            sys.stderr.flush()
            self.saved = os.dup(2)
            self.null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(self.null, 2)
        except OSError:
            self.saved = None
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            os.dup2(self.saved, 2)
            os.close(self.saved)
            os.close(self.null)


def create_landmarker(video_mode, people=1):
    path = model_path()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=path),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
        num_poses=people,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with quiet_native_logs():
        return vision.PoseLandmarker.create_from_options(options)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def joint_angle(a, b, c):
    """Angle ABC in degrees (0-180) from three (x, y) points."""
    v1, v2 = np.subtract(a, b), np.subtract(c, b)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return None
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


class Pose:
    """One person's landmarks in pixel coordinates plus derived measurements."""

    def __init__(self, landmarks, width, height, mirror=False):
        self.points = []                         # (x_px, y_px, z, visibility)
        for lm in landmarks:
            x = (1 - lm.x) if mirror else lm.x
            self.points.append((x * width, lm.y * height, lm.z, lm.visibility))
        self.angles = {name: self._angle(*idx) for name, idx in ANGLES.items()}
        self.posture = classify_posture(self)

    def visible(self, i):
        return self.points[i][3] >= VISIBLE

    def xy(self, i):
        return self.points[i][0], self.points[i][1]

    def _angle(self, a, b, c):
        if all(self.visible(i) for i in (a, b, c)):
            return joint_angle(self.xy(a), self.xy(b), self.xy(c))
        return None


def classify_posture(pose):
    """Simple rule-based posture label from landmark positions and angles."""
    v, ang = pose.visible, pose.angles
    if not (v(11) and v(12)):
        return "Body not fully visible"
    sh_y = (pose.points[11][1] + pose.points[12][1]) / 2
    labels = []

    if v(23) and v(24):                          # torso direction
        mid_sh = np.mean([pose.xy(11), pose.xy(12)], axis=0)
        mid_hip = np.mean([pose.xy(23), pose.xy(24)], axis=0)
        dx, dy = mid_hip - mid_sh
        if abs(math.degrees(math.atan2(dx, dy))) > 60:
            return "Lying down"
    knees = [ang[k] for k in ("L knee", "R knee") if ang[k] is not None]
    hips = [ang[k] for k in ("L hip", "R hip") if ang[k] is not None]
    if knees and hips:
        if min(knees) > 155 and min(hips) > 150:
            labels.append("Standing")
        elif np.mean(knees) < 130 and np.mean(hips) < 130:
            labels.append("Sitting / squatting")
        elif np.mean(hips) < 140:
            labels.append("Bending forward")

    wrists_up = [v(i) and pose.points[i][1] < sh_y - 20 for i in (15, 16)]
    elbows_straight = all(ang[e] is not None and ang[e] > 150 for e in ("L elbow", "R elbow"))
    shoulders_out = all(ang[s] is not None and 70 <= ang[s] <= 110
                        for s in ("L shoulder", "R shoulder"))

    def arm_horizontal(sh, wr):                   # works without the hips in view
        dx = pose.points[wr][0] - pose.points[sh][0]
        dy = pose.points[wr][1] - pose.points[sh][1]
        return v(wr) and abs(math.degrees(math.atan2(abs(dy), abs(dx) + 1e-6))) < 25

    arms_out = arm_horizontal(11, 15) and arm_horizontal(12, 16) and \
        abs(pose.points[15][0] - pose.points[16][0]) > \
        1.8 * abs(pose.points[11][0] - pose.points[12][0])
    if elbows_straight and (shoulders_out or arms_out):
        labels.append("T-pose")
    elif all(wrists_up):
        labels.append("Both arms raised")
    elif any(wrists_up):
        labels.append("One arm raised")

    if not labels:
        tilt = math.degrees(math.atan2(pose.points[12][1] - pose.points[11][1],
                                       pose.points[12][0] - pose.points[11][0]))
        tilt = (tilt + 90) % 180 - 90            # ignore which side is which
        labels.append("Leaning" if abs(tilt) > 12 else "Upright (upper body)")
    return ", ".join(labels)


# --------------------------------------------------------------------------
# Tracking across frames
# --------------------------------------------------------------------------
class AngleTracker:
    """Smooths angles between frames and keeps a short history for graphing."""

    def __init__(self, length=150, alpha=0.4, posture_window=10):
        self.alpha = alpha
        self.smooth = {}
        self.history = {name: deque(maxlen=length) for name in HISTORY_JOINTS}
        self.postures = deque(maxlen=posture_window)

    def update(self, pose):
        if pose:                                 # posture = most common recent label
            self.postures.append(pose.posture)
            pose.posture = max(set(self.postures), key=self.postures.count)
        else:
            self.postures.clear()
        for name, value in (pose.angles if pose else {n: None for n in ANGLES}).items():
            if value is None:
                self.smooth.pop(name, None)
            else:
                prev = self.smooth.get(name)
                self.smooth[name] = value if prev is None else \
                    self.alpha * value + (1 - self.alpha) * prev
            if name in self.history:
                self.history[name].append(self.smooth.get(name))
        if pose:
            pose.angles = {n: self.smooth.get(n) for n in ANGLES}


class CsvLogger:
    """Writes one row per frame: time, posture, 8 angles, then x, y, z,
    visibility for all 33 landmarks of the first person."""

    def __init__(self, path):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        header = ["frame", "time_s", "posture"] + [f"angle_{n.replace(' ', '_')}" for n in ANGLES]
        for i in range(33):
            header += [f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_visibility"]
        self.writer.writerow(header)
        self.path = path

    def log(self, frame_no, t, pose):
        if pose is None:
            return
        row = [frame_no, f"{t:.3f}", pose.posture]
        row += ["" if pose.angles[n] is None else f"{pose.angles[n]:.1f}" for n in ANGLES]
        for x, y, z, vis in pose.points:
            row += [f"{x:.1f}", f"{y:.1f}", f"{z:.4f}", f"{vis:.3f}"]
        self.writer.writerow(row)

    def close(self):
        self.file.close()
        print(f"Saved joint coordinates to {self.path}")


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def side_color(i):
    """Face points (0-10) neutral; body points: odd = left side, even = right."""
    if i <= 10:
        return MID_COLOR
    return LEFT_COLOR if i % 2 == 1 else RIGHT_COLOR


def draw_skeleton(frame, pose):
    for a, b in CONNECTIONS:
        if pose.visible(a) and pose.visible(b):
            color = side_color(a) if side_color(a) == side_color(b) else MID_COLOR
            cv2.line(frame, tuple(map(int, pose.xy(a))), tuple(map(int, pose.xy(b))),
                     color, 3, cv2.LINE_AA)
    for i in range(33):
        if pose.visible(i):
            r = 6 if i in dict(KEY_POINTS).values() else 3
            cv2.circle(frame, tuple(map(int, pose.xy(i))), r, WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(map(int, pose.xy(i))), r, side_color(i), 2, cv2.LINE_AA)
    for name, (_, j, _) in ANGLES.items():       # angle values beside joints
        value = pose.angles[name]
        if value is not None:
            x, y = map(int, pose.xy(j))
            put_text(frame, f"{value:.0f}", (x + 8, y - 8), 0.5)


def put_text(img, text, org, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, DARK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def side_panel(height, pose, tracker=None):
    panel = np.full((max(height, 560), PANEL_W, 3), DARK, np.uint8)
    y = 26

    def line(text, color=WHITE, scale=0.5, dy=21, x=12):
        nonlocal y
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += dy

    if pose is None:
        line("No person detected", scale=0.6)
        line("Step back so your upper body", GREY)
        line("(or whole body) is in view.", GREY)
        return panel[:height]

    cv2.circle(panel, (18, y - 5), 6, LEFT_COLOR, -1)
    cv2.putText(panel, "person's left", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1,
                cv2.LINE_AA)
    cv2.circle(panel, (160, y - 5), 6, RIGHT_COLOR, -1)
    cv2.putText(panel, "right", (172, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1,
                cv2.LINE_AA)
    y += 28
    line("Posture", GREY, dy=22)
    for part in wrap(pose.posture, 26):
        line(part, (120, 230, 120), 0.6, 24)
    y += 6
    cols = (12, 112, 228)                         # joint | x, y | angle
    for text, x in zip(("Joint", "x, y (px)", "Angle"), cols):
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA)
    y += 21
    for name, idx in KEY_POINTS:
        cells = [name]
        if pose.visible(idx):
            px, py = pose.xy(idx)
            ang = pose.angles.get(name)
            cells += [f"{px:.0f}, {py:.0f}", "" if ang is None else f"{ang:.0f} deg"]
            color = WHITE
        else:
            cells += ["not visible", ""]
            color = GREY
        for text, x in zip(cells, cols):
            cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                        cv2.LINE_AA)
        y += 21

    if tracker:                                  # angle history graph
        y += 8
        line("Angle history (last 5 s)", GREY, dy=8)
        gx0, gy0, gw, gh = 12, y, PANEL_W - 24, 110
        cv2.rectangle(panel, (gx0, gy0), (gx0 + gw, gy0 + gh), (55, 55, 55), 1)
        for deg in (45, 90, 135):
            yy = gy0 + gh - int(gh * deg / 180)
            cv2.line(panel, (gx0, yy), (gx0 + gw, yy), (45, 45, 45), 1)
        for name, values in tracker.history.items():
            n = len(values)
            pts = [(gx0 + int(gw * k / max(1, values.maxlen - 1)), gy0 + gh - int(gh * v / 180))
                   for k, v in enumerate(values) if v is not None]
            if n and len(pts) > 1:
                cv2.polylines(panel, [np.array(pts, np.int32)], False, HISTORY_COLORS[name], 2)
        y = gy0 + gh + 18
        for k, name in enumerate(HISTORY_JOINTS):
            x = 12 + (k % 2) * 140
            cv2.line(panel, (x, y - 4 + (k // 2) * 20), (x + 18, y - 4 + (k // 2) * 20),
                     HISTORY_COLORS[name], 3)
            cv2.putText(panel, name, (x + 24, y + (k // 2) * 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, WHITE, 1, cv2.LINE_AA)
    return panel[:height]


def wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur] if cur else lines


def render(frame, poses, tracker=None, hud=None):
    for p in poses:
        draw_skeleton(frame, p)
    if hud:
        for k, text in enumerate(hud):
            put_text(frame, text, (10, 24 + k * 22), 0.55)
    if frame.shape[0] < 560:                     # make room for the panel
        pad = np.full((560 - frame.shape[0], frame.shape[1], 3), DARK, np.uint8)
        frame = np.vstack([frame, pad])
    return np.hstack([frame, side_panel(frame.shape[0], poses[0] if poses else None, tracker)])


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def to_mp_image(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def run_image(path, people=1, show=True):
    image = read_image(path)
    if image is None:
        sys.exit(f"Could not read image: {path}")
    scale = 1280 / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    with create_landmarker(video_mode=False, people=people) as landmarker, \
            quiet_native_logs():
        result = landmarker.detect(to_mp_image(image))
    h, w = image.shape[:2]
    poses = [Pose(lms, w, h) for lms in result.pose_landmarks]
    print(f"{len(poses)} person(s) detected")
    for n, p in enumerate(poses, 1):
        print(f"Person {n}: posture = {p.posture}")
        for name, idx in KEY_POINTS:
            x, y, _, vis = p.points[idx]
            ang = p.angles.get(name)
            print(f"  {name:<11} x={x:6.1f}  y={y:6.1f}  visibility={vis:.2f}"
                  + (f"  angle={ang:5.1f}" if ang is not None else ""))
        for name in ("L hip", "R hip"):
            if p.angles[name] is not None:
                print(f"  {name} angle = {p.angles[name]:.1f}")
    out_img = render(image.copy(), poses)
    out = Path(path).with_name(Path(path).stem + "_result.jpg")
    cv2.imencode(".jpg", out_img)[1].tofile(str(out))
    print(f"Saved: {out}")
    if show:
        cv2.imshow("Human Pose Estimation", out_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return poses


def run_stream(source, is_webcam, people=1, save=None, csv_path=None):
    if is_webcam:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(source, backend)
    else:
        cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        sys.exit(f"Could not open {'webcam ' + str(source) if is_webcam else source}.")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    tracker = AngleTracker()
    logger = CsvLogger(csv_path) if csv_path else None
    writer = None
    frame_no, start, fps, last, paused = 0, time.perf_counter(), 0.0, time.perf_counter(), False
    print("Keys: q = quit, s = snapshot, space = pause")
    with create_landmarker(video_mode=True, people=people) as landmarker:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                t = (time.perf_counter() - start) if is_webcam else frame_no / fps_in
                result = landmarker.detect_for_video(to_mp_image(frame), int(t * 1000))
                h, w = frame.shape[:2]
                if is_webcam:
                    frame = cv2.flip(frame, 1)   # mirror view; labels stay correct
                poses = [Pose(lms, w, h, mirror=is_webcam) for lms in result.pose_landmarks]
                tracker.update(poses[0] if poses else None)
                if logger:
                    logger.log(frame_no, t, poses[0] if poses else None)
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now
                hud = [f"People: {len(poses)}  |  {fps:.0f} FPS",
                       "q: quit   s: snapshot   space: pause"]
                view = render(frame, poses, tracker, hud)
                if save:
                    if writer is None:
                        writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps_in, (view.shape[1], view.shape[0]))
                    writer.write(view)
            cv2.imshow("Human Pose Estimation", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty("Human Pose Estimation",
                                                        cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("s"):
                out = HERE / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(out), view)
                print(f"Saved {out.name}")
    cap.release()
    if writer:
        writer.release()
        print(f"Saved annotated video to {save}")
    if logger:
        logger.close()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Human pose estimation with MediaPipe")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--image", help="analyse a photo")
    src.add_argument("--video", help="analyse a video file")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--people", type=int, default=1, help="max people to track (default 1)")
    parser.add_argument("--save", help="with --video or webcam: save the annotated video (.mp4)")
    parser.add_argument("--csv", help="save joint coordinates and angles per frame to a CSV file")
    parser.add_argument("--no-show", action="store_true", help="with --image: don't open a window")
    args = parser.parse_args()

    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    if args.image:
        run_image(args.image, args.people, show=not args.no_show)
    elif args.video:
        run_stream(args.video, False, args.people, args.save, args.csv)
    else:
        run_stream(args.camera, True, args.people, args.save, args.csv)


if __name__ == "__main__":
    main()
