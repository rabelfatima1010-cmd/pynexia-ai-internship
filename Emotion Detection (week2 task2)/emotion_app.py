"""
Emotion Detection (OpenCV + FER+ CNN)

Pipeline for every video frame (or photo):
    1. Capture    - read a frame from the webcam (or load an image)
    2. Detect     - find faces with YuNet, OpenCV's DNN face detector
    3. Preprocess - crop each face to a square with a small margin, convert to
                    grayscale, resize to 64x64 pixels (the model's input) and
                    even out lighting with CLAHE
    4. Classify   - a convolutional neural network trained on FER+ (Microsoft's
                    relabelled FER2013 dataset) outputs a score for 8 emotions;
                    softmax turns the scores into probabilities. The face and
                    its mirror image are both classified and averaged.
                    A sensitivity level (1-5) lowers the weight of Neutral so
                    milder expressions show up.
    5. Smooth     - average each face's probabilities over recent frames so
                    the label doesn't flicker
    6. Display    - box + "Happy 87%" label on each face, a bar chart of all
                    emotions for the main face, and the 64x64 preprocessed
                    face the model actually sees

Usage:
    python emotion_app.py                  live webcam
    python emotion_app.py --image me.jpg   analyse a photo, saves me_result.jpg
    python emotion_app.py --sensitivity 4  more sensitive to mild expressions
    python emotion_app.py --basic          without the enhancements (for comparison)

Webcam keys:  q = quit   s = save snapshot   + / - = sensitivity
              e = enhancements on/off
"""

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"

MODELS = {
    "yunet": ("face_detection_yunet_2023mar.onnx",
              "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
              "face_detection_yunet_2023mar.onnx"),
    "ferplus": ("emotion-ferplus-8.onnx",
                "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
                "emotion_ferplus/model/emotion-ferplus-8.onnx"),
}

# Output order of the FER+ model
EMOTIONS = ["Neutral", "Happy", "Surprised", "Sad", "Angry", "Disgust", "Fear", "Contempt"]
COLORS = {                                       # BGR
    "Neutral": (200, 200, 200), "Happy": (80, 200, 80), "Surprised": (0, 200, 255),
    "Sad": (230, 140, 60), "Angry": (60, 60, 230), "Disgust": (60, 160, 120),
    "Fear": (200, 90, 200), "Contempt": (120, 120, 160),
}
WHITE, DARK = (255, 255, 255), (30, 30, 30)
INPUT_SIZE = 64


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def model_path(key):
    """Return a model's local path, downloading it the first time."""
    filename, url = MODELS[key]
    path = MODEL_DIR / filename
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    MODEL_DIR.mkdir(exist_ok=True)
    print(f"Downloading {filename} (first run only)...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f"Could not download {filename}: {e}\n"
                 f"Download it manually from {url} into {MODEL_DIR}")
    print(f"  saved {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
    return str(path)


class FaceDetector:
    def __init__(self, score_threshold=0.8):
        self.net = cv2.FaceDetectorYN.create(model_path("yunet"), "", (320, 320),
                                             score_threshold, 0.3, 5000)

    def detect(self, image):
        h, w = image.shape[:2]
        self.net.setInputSize((w, h))
        _, faces = self.net.detect(image)
        return [] if faces is None else [f[:4].astype(int) for f in faces]


# Sensitivity level -> weight applied to "Neutral". FER+ was trained on strong,
# often posed expressions, so mild real-life expressions tend to score as
# Neutral. A lower weight lets the strongest non-neutral emotion show through.
NEUTRAL_WEIGHTS = {1: 1.0, 2: 0.8, 3: 0.6, 4: 0.45, 5: 0.3}


class EmotionClassifier:
    """FER+ CNN with optional enhancements (on by default):
        - lighting: CLAHE evens out brightness and contrast on the face
        - mirror:   average the prediction for the face and its mirror image
        - crop:     tighter crop, closer to how FER faces are framed
    plus a sensitivity level (1-5) that reduces the weight of Neutral."""

    def __init__(self, enhanced=True, sensitivity=3):
        self.net = cv2.dnn.readNetFromONNX(model_path("ferplus"))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self.enhanced = enhanced
        self.sensitivity = sensitivity

    def preprocess(self, image, box):
        """Square crop around the face -> grayscale -> 64x64 (-> CLAHE)."""
        margin = 0.08 if self.enhanced else 0.15
        x, y, w, h = box
        side = int(max(w, h) * (1 + 2 * margin))
        cx, cy = x + w // 2, y + h // 2
        H, W = image.shape[:2]
        x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        x1, y1 = min(W, x0 + side), min(H, y0 + side)
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        return self.clahe.apply(face) if self.enhanced else face

    def _raw_probs(self, face64):
        blob = face64.astype(np.float32).reshape(1, 1, INPUT_SIZE, INPUT_SIZE)
        self.net.setInput(blob)
        scores = self.net.forward().flatten()
        exp = np.exp(scores - scores.max())     # softmax
        return exp / exp.sum()

    def predict(self, face64):
        """Return probabilities for the 8 emotions (sums to 1)."""
        probs = self._raw_probs(face64)
        if self.enhanced:                        # average with the mirror image
            probs = (probs + self._raw_probs(cv2.flip(face64, 1))) / 2
        probs = probs.copy()
        probs[0] *= NEUTRAL_WEIGHTS[self.sensitivity]
        return probs / probs.sum()


# --------------------------------------------------------------------------
# Per-face smoothing between frames
# --------------------------------------------------------------------------
class Smoother:
    """Match each face to the nearest face from the last frame and blend its
    probabilities, so the label is steady instead of flickering."""

    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.prev, self.tracks = [], []           # lists of (center, probs)

    def update(self, box, probs):
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        best, best_d = None, box[2] * 0.6        # must be within ~half a face
        for i, (c, _) in enumerate(self.prev):
            d = np.hypot(cx - c[0], cy - c[1])
            if d < best_d:
                best, best_d = i, d
        if best is not None:
            probs = self.alpha * probs + (1 - self.alpha) * self.prev.pop(best)[1]
        self.tracks.append(((cx, cy), probs))
        return probs

    def start_frame(self):
        self.prev, self.tracks = self.tracks, []


# --------------------------------------------------------------------------
# Analysis and drawing
# --------------------------------------------------------------------------
def analyse(image, detector, classifier, smoother=None):
    results = []
    if smoother:
        smoother.start_frame()
    for box in detector.detect(image):
        face64 = classifier.preprocess(image, box)
        probs = classifier.predict(face64)
        if smoother:
            probs = smoother.update(box, probs)
        top = int(np.argmax(probs))
        results.append({"box": box, "probs": probs, "face64": face64,
                        "emotion": EMOTIONS[top], "confidence": float(probs[top])})
    return results


def draw(frame, results):
    for r in results:
        x, y, w, h = r["box"]
        color = COLORS[r["emotion"]]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{r['emotion']} {r['confidence'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        top = max(y - th - 12, 0)
        cv2.rectangle(frame, (x, top), (x + tw + 12, top + th + 12), color, -1)
        cv2.putText(frame, label, (x + 6, top + th + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, DARK, 2, cv2.LINE_AA)
    main = max(results, key=lambda r: r["box"][2] * r["box"][3]) if results else None
    return np.hstack([frame, side_panel(frame.shape[0], main)])


def side_panel(height, result, width=240):
    """Strip beside the video: bar chart of all emotion probabilities for the
    main (largest) face, plus the 64x64 preprocessed face the model sees."""
    frame = np.full((max(height, 330), width, 3), DARK, np.uint8)
    x0, y0, row = 0, 10, 22
    if result is None:
        cv2.putText(frame, "No face detected", (10, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, WHITE, 1, cv2.LINE_AA)
        return frame[:height]
    cv2.putText(frame, "Emotion probabilities", (x0 + 10, y0 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    for i, (name, p) in enumerate(zip(EMOTIONS, result["probs"])):
        y = y0 + 40 + i * row
        cv2.putText(frame, name, (x0 + 10, y + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, WHITE, 1, cv2.LINE_AA)
        bx = x0 + 90
        cv2.rectangle(frame, (bx, y + 3), (bx + 100, y + 16), (70, 70, 70), -1)
        cv2.rectangle(frame, (bx, y + 3), (bx + int(100 * p), y + 16), COLORS[name], -1)
        cv2.putText(frame, f"{p * 100:.0f}%", (bx + 104, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)
    fy = y0 + 40 + row * len(EMOTIONS) + 6
    cv2.putText(frame, "Model input (64x64)", (x0 + 10, fy + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    face = cv2.cvtColor(result["face64"], cv2.COLOR_GRAY2BGR)
    frame[fy + 20:fy + 20 + INPUT_SIZE, x0 + 150:x0 + 150 + INPUT_SIZE] = face
    return frame[:height]


def draw_hud(frame, lines):
    for i, text in enumerate(lines):
        org = (10, 25 + i * 24)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, DARK, 4, cv2.LINE_AA)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def run_image(path, detector, classifier, show=True):
    image = read_image(path)
    if image is None:
        sys.exit(f"Could not read image: {path}")
    scale = 1280 / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    if image.shape[0] < 480:                     # tall enough for the side panel
        up = 480 / image.shape[0]
        image = cv2.resize(image, None, fx=up, fy=up)
    results = analyse(image, detector, classifier)
    image = draw(image, results)
    out = Path(path).with_name(Path(path).stem + "_result.jpg")
    cv2.imencode(".jpg", image)[1].tofile(str(out))
    print(f"{len(results)} face(s) found:")
    for r in results:
        top3 = sorted(zip(EMOTIONS, r["probs"]), key=lambda t: -t[1])[:3]
        print(f"  {r['emotion']:<9} {r['confidence'] * 100:5.1f}%   "
              f"(top 3: {', '.join(f'{n} {p * 100:.0f}%' for n, p in top3)})")
    print(f"Saved: {out}")
    if show:
        cv2.imshow("Emotion Detection", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return results


def run_webcam(camera, detector, classifier):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open webcam {camera}. Try --camera 1, or use --image <photo>.")
    smoother = Smoother()
    fps, last = 0.0, time.perf_counter()
    print("Webcam running. Keys: q = quit, s = snapshot, + / - = sensitivity, "
          "e = enhancements on/off")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost the webcam feed.")
            break
        frame = cv2.flip(frame, 1)
        results = analyse(frame, detector, classifier, smoother)
        frame = draw(frame, results)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        mode = "ON" if classifier.enhanced else "OFF"
        draw_hud(frame, [f"Faces: {len(results)}  |  {fps:.0f} FPS",
                         f"Sensitivity {classifier.sensitivity}/5 (+/-)  |  "
                         f"Enhancements {mode} (e)",
                         "q: quit   s: snapshot"])
        cv2.imshow("Emotion Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty("Emotion Detection",
                                                    cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("s"):
            out = HERE / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(out), frame)
            print(f"Saved {out.name}")
        if key in (ord("+"), ord("=")) and classifier.sensitivity < 5:
            classifier.sensitivity += 1
        if key in (ord("-"), ord("_")) and classifier.sensitivity > 1:
            classifier.sensitivity -= 1
        if key == ord("e"):
            classifier.enhanced = not classifier.enhanced
    cap.release()
    cv2.destroyAllWindows()


def enable_sharp_display():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Real-time emotion detection")
    parser.add_argument("--image", help="analyse a photo instead of the webcam")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--no-show", action="store_true",
                        help="with --image: save the result without opening a window")
    parser.add_argument("--sensitivity", type=int, choices=range(1, 6), default=3,
                        help="1 = plain model output ... 5 = most sensitive (default 3)")
    parser.add_argument("--basic", action="store_true",
                        help="turn off the lighting, mirror and crop enhancements")
    args = parser.parse_args()

    enable_sharp_display()
    detector = FaceDetector()
    classifier = EmotionClassifier(enhanced=not args.basic, sensitivity=args.sensitivity)
    if args.image:
        run_image(args.image, detector, classifier, show=not args.no_show)
    else:
        run_webcam(args.camera, detector, classifier)


if __name__ == "__main__":
    main()
