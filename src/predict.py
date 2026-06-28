"""
============================================================
  GROUNDNUT DISEASE DETECTION - REAL-TIME PREDICTION MODULE
============================================================
Two modes:
  1. predict_image(path)  – classify a single image file
  2. realtime_webcam()    – live webcam feed with on-screen overlay

Usage (CLI):
  python -m src.predict --mode image --path data/test/leaf.jpg
  python -m src.predict --mode webcam
"""

import os
import json
import argparse
import time
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH       = "outputs/best_model.keras"
CLASS_NAMES_PATH = "outputs/class_names.json"
IMG_SIZE         = (224, 224)
CONFIDENCE_THRESH = 0.60   # flag low-confidence predictions

# Colour lookup for on-screen bounding boxes / text
CLASS_COLORS = [
    (0, 200, 0),     # green  – Healthy
    (0, 60, 255),    # blue   – Leaf Spot
    (0, 200, 255),   # yellow – Rust
    (0, 0, 255),     # red    – Early Leaf Blight
]


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def load_model_and_classes(model_path=MODEL_PATH,
                            class_names_path=CLASS_NAMES_PATH):
    print("⏳  Loading model …")
    model = tf.keras.models.load_model(model_path)
    with open(class_names_path) as f:
        class_names = json.load(f)
    print(f"✅  Model ready  |  Classes: {class_names}")
    return model, class_names


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Convert an OpenCV BGR frame into a normalised model input tensor.
    (OpenCV uses BGR channel order; we convert to RGB first.)
    """
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE)
    tensor  = resized.astype("float32") / 255.0
    return np.expand_dims(tensor, axis=0)   # shape: (1, 224, 224, 3)


def predict_tensor(model, tensor: np.ndarray, class_names: list) -> tuple:
    """
    Returns (predicted_class_name, confidence_float, all_probs_array).
    """
    probs     = model.predict(tensor, verbose=0)[0]   # shape: (num_classes,)
    class_idx = int(np.argmax(probs))
    confidence = float(probs[class_idx])
    return class_names[class_idx], confidence, probs


def draw_overlay(frame, label, confidence, probs, class_names):
    """
    Render prediction label + confidence bar on the frame in-place.
    Returns the annotated frame.
    """
    h, w = frame.shape[:2]
    color = CLASS_COLORS[class_names.index(label) % len(CLASS_COLORS)]

    # ── Top banner ──────────────────────────────
    banner_h = 55
    cv2.rectangle(frame, (0, 0), (w, banner_h), (0, 0, 0), -1)

    flag = " ⚠ LOW CONF" if confidence < CONFIDENCE_THRESH else ""
    text = f"{label.upper()}{flag}  ({confidence*100:.1f}%)"
    cv2.putText(frame, text, (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    # ── Confidence bars for all classes ─────────
    bar_x0  = 12
    bar_y0  = h - (len(class_names) * 22 + 12)
    bar_w   = 200

    for i, (cls, prob) in enumerate(zip(class_names, probs)):
        y = bar_y0 + i * 22
        filled = int(prob * bar_w)
        c = CLASS_COLORS[i % len(CLASS_COLORS)]
        cv2.rectangle(frame, (bar_x0, y), (bar_x0 + bar_w, y + 16), (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x0, y), (bar_x0 + filled, y + 16), c, -1)
        cv2.putText(frame, f"{cls[:20]}  {prob*100:.0f}%",
                    (bar_x0 + bar_w + 8, y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # ── Frame border ────────────────────────────
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 3)

    return frame


# ─────────────────────────────────────────────
#  MODE 1 – SINGLE IMAGE PREDICTION
# ─────────────────────────────────────────────

def predict_image(image_path: str, model=None, class_names=None,
                  save_result: bool = True) -> dict:
    """
    Classify one image and display + save the annotated result.

    Returns a dict with keys: label, confidence, probabilities.
    """
    if model is None:
        model, class_names = load_model_and_classes()

    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    tensor = preprocess_frame(frame)
    label, confidence, probs = predict_tensor(model, tensor, class_names)

    print(f"\n🌿  Prediction : {label}")
    print(f"   Confidence  : {confidence*100:.2f} %")
    print("\n   All class probabilities:")
    for cls, p in zip(class_names, probs):
        bar = "█" * int(p * 30)
        print(f"   {cls:<25} {bar} {p*100:.2f}%")

    annotated = draw_overlay(frame.copy(), label, confidence, probs, class_names)

    if save_result:
        out_path = "outputs/predicted_" + os.path.basename(image_path)
        cv2.imwrite(out_path, annotated)
        print(f"\n💾  Saved annotated image → {out_path}")

    # Display (press any key to close)
    cv2.imshow("Groundnut Disease Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return {"label": label, "confidence": confidence,
            "probabilities": dict(zip(class_names, probs.tolist()))}


# ─────────────────────────────────────────────
#  MODE 2 – LIVE WEBCAM
# ─────────────────────────────────────────────

def realtime_webcam(camera_index: int = 0, model=None, class_names=None):
    """
    Open webcam and classify every frame.

    Controls
    --------
    Q / ESC  – quit
    S        – save current frame to outputs/snapshot_<timestamp>.jpg
    """
    if model is None:
        model, class_names = load_model_and_classes()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"❌  Cannot open camera index {camera_index}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n📷  Webcam running.  Press Q / ESC to quit,  S to snapshot.\n")

    fps_deque = []
    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Frame grab failed; retrying …")
            continue

        tensor = preprocess_frame(frame)
        label, confidence, probs = predict_tensor(model, tensor, class_names)
        annotated = draw_overlay(frame, label, confidence, probs, class_names)

        # FPS counter
        fps_deque.append(1.0 / max(time.perf_counter() - t0, 1e-6))
        if len(fps_deque) > 30: fps_deque.pop(0)
        fps_txt = f"FPS: {np.mean(fps_deque):.1f}"
        cv2.putText(annotated, fps_txt, (annotated.shape[1] - 110, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        cv2.imshow("Groundnut Disease Detection  [Q=quit | S=snapshot]", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):   # Q or ESC
            break
        elif key == ord("s"):
            ts   = int(time.time())
            path = f"outputs/snapshot_{ts}.jpg"
            cv2.imwrite(path, annotated)
            print(f"📸  Snapshot saved → {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("👋  Webcam closed.")


# ─────────────────────────────────────────────
#  CLI ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    parser = argparse.ArgumentParser(description="Groundnut Disease Predictor")
    parser.add_argument("--mode", choices=["image", "webcam"], default="image",
                        help="Prediction mode")
    parser.add_argument("--path", type=str, default="",
                        help="Path to image file (required for --mode image)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index for webcam mode")
    args = parser.parse_args()

    mdl, cls_names = load_model_and_classes()

    if args.mode == "image":
        if not args.path:
            parser.error("--path is required when --mode image")
        predict_image(args.path, model=mdl, class_names=cls_names)
    else:
        realtime_webcam(camera_index=args.camera, model=mdl, class_names=cls_names)
