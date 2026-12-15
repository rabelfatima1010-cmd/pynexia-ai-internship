"""
Face Detection & Recognition (OpenCV)

Detection (choose with --detector):
    dnn   - YuNet, OpenCV's deep-learning face detector (default, more accurate,
            also finds 5 facial landmarks used to align the face)
    haar  - classic Haar Cascade (frontal face) detector

Recognition:
    Every face is aligned, cropped to 112x112 and passed through SFace, a deep
    network that turns a face into a 128-number feature embedding. Two photos
    of the same person give embeddings that point in nearly the same
    direction, so we compare them with cosine similarity:
        similarity >= 0.363 (OpenCV's recommended threshold) -> same person
        otherwise                                            -> "Unknown"

Known people:
    Put a few clear photos of each person in   known_faces/<Name>/
    e.g. known_faces/Rabel/1.jpg, known_faces/Rabel/2.jpg
    or capture them with the webcam:   python face_app.py --register Rabel

Usage:
    python face_app.py                       live webcam (DNN detector)
    python face_app.py --detector haar       live webcam (Haar Cascade)
    python face_app.py --image group.jpg     annotate a photo, saves group_result.jpg
    python face_app.py --register Rabel      add a person from the webcam

Webcam keys:  q = quit   s = save snapshot   r = reload known faces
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
KNOWN_DIR = HERE / "known_faces"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "yunet": ("face_detection_yunet_2023mar.onnx",
              f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "sface": ("face_recognition_sface_2021dec.onnx",
              f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx"),
}

MATCH_THRESHOLD = 0.363          # cosine similarity (OpenCV SFace recommendation)
GREEN, RED, WHITE, DARK = (80, 200, 80), (60, 60, 230), (255, 255, 255), (30, 30, 30)


# --------------------------------------------------------------------------
# Model files
# --------------------------------------------------------------------------
def model_path(key):
    """Return the local path of a model, downloading it the first time."""
    filename, url = MODELS[key]
    path = MODEL_DIR / filename
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    MODEL_DIR.mkdir(exist_ok=True)
    print(f"Downloading {filename} from OpenCV Model Zoo (first run only)...")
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


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
class YuNetDetector:
    """DNN face detector. Returns rows of 15 numbers:
    x, y, w, h, 5 landmarks (x, y) pairs, score."""

    name = "DNN (YuNet)"

    def __init__(self, score_threshold=0.8):
        self.net = cv2.FaceDetectorYN.create(
            model_path("yunet"), "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, image):
        h, w = image.shape[:2]
        self.net.setInputSize((w, h))
        _, faces = self.net.detect(image)
        return [] if faces is None else list(faces)


class HaarDetector:
    """Haar Cascade face detector. Haar gives only a box, so for recognition
    we run YuNet inside that box to find the landmarks needed for alignment."""

    name = "Haar Cascade"

    def __init__(self):
        xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(xml)
        if self.cascade.empty():
            sys.exit(f"Could not load Haar Cascade: {xml}")
        self.landmarker = YuNetDetector(score_threshold=0.5)

    def detect(self, image):
        gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                              minSize=(60, 60))
        faces = []
        H, W = image.shape[:2]
        for (x, y, w, h) in boxes:
            row = np.zeros(15, dtype=np.float32)
            row[:4] = (x, y, w, h)
            row[14] = 1.0                         # Haar gives no score
            # landmarks from YuNet inside a padded crop (for alignment)
            px, py = int(w * 0.3), int(h * 0.3)
            x0, y0 = max(0, x - px), max(0, y - py)
            x1, y1 = min(W, x + w + px), min(H, y + h + py)
            found = self.landmarker.detect(np.ascontiguousarray(image[y0:y1, x0:x1]))
            if found:
                best = max(found, key=lambda f: f[14])
                row[4:14] = best[4:14] + np.tile([x0, y0], 5)
            faces.append(row)
        return faces


# --------------------------------------------------------------------------
# Recognition
# --------------------------------------------------------------------------
class FaceRecognizer:
    def __init__(self):
        self.model = cv2.FaceRecognizerSF.create(model_path("sface"), "")
        self.aligner = YuNetDetector()
        self.known = []                           # list of (name, embedding)

    def embedding(self, image, face_row):
        if np.any(face_row[4:14]):                # landmarks available: align
            crop = self.model.alignCrop(image, face_row)
        else:                                     # fallback: plain crop
            x, y, w, h = [max(0, int(v)) for v in face_row[:4]]
            crop = cv2.resize(image[y:y + h, x:x + w], (112, 112))
        return self.model.feature(crop).copy()

    def load_known_faces(self):
        """Build embeddings for every photo in known_faces/<Name>/."""
        self.known = []
        KNOWN_DIR.mkdir(exist_ok=True)
        skipped = []
        for person_dir in sorted(p for p in KNOWN_DIR.iterdir() if p.is_dir()):
            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                image = read_image(img_path)
                faces = self.aligner.detect(image) if image is not None else []
                if not faces:
                    skipped.append(img_path.name)
                    continue
                largest = max(faces, key=lambda f: f[2] * f[3])
                self.known.append((person_dir.name, self.embedding(image, largest)))
        people = sorted({n for n, _ in self.known})
        print(f"Known faces: {len(self.known)} photo(s) of {len(people)} people"
              + (f" ({', '.join(people)})" if people else
                 " - add photos to known_faces/<Name>/ to enable recognition"))
        if skipped:
            print(f"  No face found in: {', '.join(skipped)}")

    def identify(self, embedding):
        """Return (name, similarity). Name is 'Unknown' below the threshold."""
        best_name, best_score = "Unknown", 0.0
        for name, known in self.known:
            score = self.model.match(embedding, known, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_name, best_score = name, score
        if best_score < MATCH_THRESHOLD:
            best_name = "Unknown"
        return best_name, best_score


# --------------------------------------------------------------------------
# Pipeline and drawing
# --------------------------------------------------------------------------
def read_image(path):
    """cv2.imread can't open paths with non-ASCII characters on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def process(image, detector, recognizer):
    """Detect and recognise every face. Returns a list of result dicts."""
    results = []
    for face in detector.detect(image):
        name, score = recognizer.identify(recognizer.embedding(image, face))
        results.append({"box": [int(v) for v in face[:4]], "landmarks": face[4:14],
                        "name": name, "score": score})
    return results


def draw(image, results):
    for r in results:
        x, y, w, h = r["box"]
        known = r["name"] != "Unknown"
        color = GREEN if known else RED
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        for i in range(0, 10, 2):
            if r["landmarks"][i]:
                cv2.circle(image, (int(r["landmarks"][i]), int(r["landmarks"][i + 1])),
                           2, color, -1)
        label = f"{r['name']} ({r['score'] * 100:.0f}%)" if known else "Unknown"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(y - th - 10, 0)
        cv2.rectangle(image, (x, top), (x + tw + 10, top + th + 10), color, -1)
        cv2.putText(image, label, (x + 5, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, WHITE, 2, cv2.LINE_AA)
    return image


def draw_hud(frame, lines):
    for i, text in enumerate(lines):
        org = (10, 25 + i * 24)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, DARK, 4, cv2.LINE_AA)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)


def fit(image, max_side=1280):
    """Shrink very large photos so detection stays fast."""
    scale = max_side / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit(f"Could not open webcam {index}. Try --camera 1, or use --image <photo>.")
    return cap


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def run_image(path, detector, recognizer, show=True):
    image = read_image(path)
    if image is None:
        sys.exit(f"Could not read image: {path}")
    image = fit(image)
    results = process(image, detector, recognizer)
    draw(image, results)
    draw_hud(image, [f"{detector.name}  |  faces: {len(results)}"])
    out = Path(path).with_name(Path(path).stem + "_result.jpg")
    cv2.imencode(".jpg", image)[1].tofile(str(out))
    print(f"{len(results)} face(s) found:")
    for r in results:
        print(f"  {r['name']:<12} similarity {r['score']:.3f}  box {r['box']}")
    print(f"Saved: {out}")
    if show:
        cv2.imshow("Face Detection & Recognition", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return results


def run_webcam(camera, detector, recognizer):
    cap = open_camera(camera)
    fps, last = 0.0, time.perf_counter()
    print("Webcam running. Keys: q = quit, s = save snapshot, r = reload known faces")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost the webcam feed.")
            break
        frame = cv2.flip(frame, 1)                # mirror view
        results = process(frame, detector, recognizer)
        draw(frame, results)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        draw_hud(frame, [f"{detector.name}  |  faces: {len(results)}  |  {fps:.0f} FPS",
                         "q: quit   s: snapshot   r: reload faces"])
        cv2.imshow("Face Detection & Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(
                "Face Detection & Recognition", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("s"):
            out = HERE / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(out), frame)
            print(f"Saved {out.name}")
        if key == ord("r"):
            recognizer.load_known_faces()
    cap.release()
    cv2.destroyAllWindows()


def run_register(name, camera, samples=5):
    """Capture face photos of one person into known_faces/<name>/."""
    folder = KNOWN_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    detector = YuNetDetector()
    cap = open_camera(camera)
    saved = len(list(folder.glob("*.jpg")))
    target = saved + samples
    print(f"Registering '{name}'. Look at the camera: {samples} photos are taken "
          f"automatically (or press SPACE). Turn your head slightly between shots. q = stop.")
    seen_since = None                            # when one face first became steady
    last_shot = 0.0
    while saved < target:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        faces = detector.detect(frame)
        view = frame.copy()
        for f in faces:
            x, y, w, h = [int(v) for v in f[:4]]
            cv2.rectangle(view, (x, y), (x + w, y + h),
                          GREEN if len(faces) == 1 else RED, 2)
        now = time.perf_counter()
        one_face = len(faces) == 1
        seen_since = (seen_since or now) if one_face else None
        auto = one_face and now - seen_since > 1.0 and now - last_shot > 1.5
        msg = ("Hold still - capturing..." if one_face else
               "No face found" if not faces else "Only one person in view, please")
        draw_hud(view, [f"Registering {name}: {saved}/{target}", msg])
        cv2.imshow("Register face", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty("Register face",
                                                    cv2.WND_PROP_VISIBLE) < 1:
            break
        if one_face and (auto or key == ord(" ")):
            last_shot = now
            saved += 1
            cv2.imencode(".jpg", frame)[1].tofile(str(folder / f"{name}_{saved}.jpg"))
            print(f"  captured {saved}/{target}")
    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Photos are in {folder}")


def main():
    parser = argparse.ArgumentParser(description="Face detection & recognition with OpenCV")
    parser.add_argument("--detector", choices=["dnn", "haar"], default="dnn",
                        help="face detector to use (default: dnn)")
    parser.add_argument("--image", help="annotate a photo instead of using the webcam")
    parser.add_argument("--register", metavar="NAME",
                        help="capture photos of a person from the webcam")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--no-show", action="store_true",
                        help="with --image: save the result without opening a window")
    args = parser.parse_args()

    if args.register:
        run_register(args.register, args.camera)
        return

    detector = YuNetDetector() if args.detector == "dnn" else HaarDetector()
    recognizer = FaceRecognizer()
    recognizer.load_known_faces()

    if args.image:
        run_image(args.image, detector, recognizer, show=not args.no_show)
    else:
        run_webcam(args.camera, detector, recognizer)


if __name__ == "__main__":
    main()
