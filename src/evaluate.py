"""
============================================================
  GROUNDNUT DISEASE DETECTION - EVALUATION MODULE
============================================================
Generates confusion matrix, classification report, and
per-class accuracy for the saved model.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (confusion_matrix, classification_report,
                              accuracy_score, ConfusionMatrixDisplay)

from src.data_preprocessing import build_generators, DATASET_DIR, IMG_SIZE, BATCH_SIZE

MODEL_PATH      = "outputs/best_model.keras"
CLASS_NAMES_PATH = "outputs/class_names.json"


# ─────────────────────────────────────────────
#  LOAD MODEL & GENERATE PREDICTIONS
# ─────────────────────────────────────────────

def evaluate(model_path: str = MODEL_PATH,
             class_names_path: str = CLASS_NAMES_PATH):
    """
    End-to-end evaluation:
      1. Load saved model
      2. Run inference on validation set
      3. Print metrics
      4. Save confusion matrix + per-class bar chart
    """

    # ── Load model ──────────────────────────────
    print(f"⏳  Loading model from {model_path} …")
    model = tf.keras.models.load_model(model_path)

    # ── Load class names ────────────────────────
    with open(class_names_path) as f:
        class_names = json.load(f)

    # ── Build validation generator (NO augmentation) ──
    _, val_gen, _ = build_generators(
        dataset_dir = DATASET_DIR,
        img_size    = IMG_SIZE,
        batch_size  = BATCH_SIZE,
    )
    val_gen.reset()

    # ── Predict ─────────────────────────────────
    print("🔍  Running predictions on validation set …")
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred       = np.argmax(y_pred_probs, axis=1)   # predicted class indices
    y_true       = val_gen.classes                    # ground-truth indices

    # ── Metrics ─────────────────────────────────
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'='*55}")
    print(f"  Overall Accuracy : {acc * 100:.2f} %")
    print(f"{'='*55}")

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\nClassification Report:\n")
    print(report)

    with open("outputs/classification_report.txt", "w") as f:
        f.write(f"Overall Accuracy: {acc*100:.2f}%\n\n")
        f.write(report)
    print("📄  Report saved → outputs/classification_report.txt")

    # ── Confusion Matrix ────────────────────────
    plot_confusion_matrix(y_true, y_pred, class_names)

    # ── Per-class accuracy bar chart ────────────
    plot_per_class_accuracy(y_true, y_pred, class_names)

    return acc, report


# ─────────────────────────────────────────────
#  CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Confusion matrix cell[i][j] = how many class-i images were
    predicted as class j.  Perfect model has values only on diagonal.
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, cmap="Blues", xticks_rotation=25)
    ax.set_title("Confusion Matrix – Groundnut Disease DCNN", fontsize=14)
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", bbox_inches="tight", dpi=130)
    plt.show()
    print("🗺️   Confusion matrix saved → outputs/confusion_matrix.png")


# ─────────────────────────────────────────────
#  PER-CLASS ACCURACY BAR CHART
# ─────────────────────────────────────────────

def plot_per_class_accuracy(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    per_class = cm.diagonal() / cm.sum(axis=1) * 100   # TP / total_per_class

    colors = ["#2ecc71" if v >= 80 else "#e74c3c" for v in per_class]
    plt.figure(figsize=(10, 5))
    bars = plt.bar(class_names, per_class, color=colors, edgecolor="black")
    plt.bar_label(bars, fmt="%.1f%%", padding=3)
    plt.ylim(0, 115)
    plt.xlabel("Disease Class")
    plt.ylabel("Accuracy (%)")
    plt.title("Per-Class Accuracy", fontsize=14)
    plt.xticks(rotation=20, ha="right")
    plt.axhline(80, color="gray", linestyle="--", linewidth=1, label="80% threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/per_class_accuracy.png", bbox_inches="tight", dpi=120)
    plt.show()
    print("📊  Per-class accuracy saved → outputs/per_class_accuracy.png")


# ─────────────────────────────────────────────
#  GRAD-CAM  (explainability heat-map)
# ─────────────────────────────────────────────
# Grad-CAM highlights which pixels drove the model's decision.
# Useful to verify that the model looks at leaf lesions, not background.

def grad_cam(model_path, image_path, class_names, last_conv_layer_name=None):
    """
    Generate a Grad-CAM heat-map for a single image.
    last_conv_layer_name: name of the last Conv2D layer in your model.
                          If None, we auto-detect it.
    """
    import cv2

    model  = tf.keras.models.load_model(model_path)
    img_arr = cv2.resize(cv2.cvtColor(
                  cv2.imread(image_path), cv2.COLOR_BGR2RGB), (224, 224))
    img_arr = img_arr.astype("float32") / 255.0
    img_input = np.expand_dims(img_arr, axis=0)

    # Auto-detect last conv layer
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break

    grad_model = tf.keras.models.Model(
        inputs  = model.inputs,
        outputs = [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_input)
        pred_class = tf.argmax(predictions[0])
        loss       = predictions[:, pred_class]

    grads   = tape.gradient(loss, conv_outputs)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam     = np.dot(conv_outputs[0], weights)
    cam     = np.maximum(cam, 0)
    cam     = cv2.resize(cam.numpy(), (224, 224))
    cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(np.uint8(img_arr * 255), 0.6, heatmap, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(img_arr);  axes[0].set_title("Original")
    axes[1].imshow(cam, cmap="jet"); axes[1].set_title("Grad-CAM Heat-map")
    axes[2].imshow(overlay[:, :, ::-1]); axes[2].set_title("Overlay")
    for ax in axes: ax.axis("off")
    plt.suptitle(f"Predicted: {class_names[pred_class]}", fontsize=14)
    plt.tight_layout()
    plt.savefig("outputs/gradcam.png", bbox_inches="tight", dpi=120)
    plt.show()
    print("🔥  Grad-CAM saved → outputs/gradcam.png")


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    evaluate()
