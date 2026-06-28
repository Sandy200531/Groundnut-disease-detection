"""
============================================================
  GROUNDNUT DISEASE DETECTION - TRAINING MODULE
============================================================
Trains the DCNN, saves the best model, and plots learning curves.
"""

import os
import json
import matplotlib.pyplot as plt
import tensorflow as tf

from src.data_preprocessing import build_generators, DATASET_DIR, IMG_SIZE, BATCH_SIZE
from src.model import build_dcnn, build_transfer, compile_model

# ─────────────────────────────────────────────
#  HYPER-PARAMETERS
# ─────────────────────────────────────────────
EPOCHS          = 50
LEARNING_RATE   = 1e-3
MODEL_SAVE_PATH = "outputs/best_model.keras"  # or .h5
HISTORY_PATH    = "outputs/history.json"
USE_TRANSFER    = True    # False → use custom DCNN instead


# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────
# EarlyStopping – stops training if val_accuracy stops improving
#                 (prevents over-fitting and wasted GPU time)
# ModelCheckpoint – saves only the best checkpoint (not the last one)
# ReduceLROnPlateau – lowers LR when learning stalls (like shifting
#                     into a lower gear to make finer adjustments)

def get_callbacks(save_path: str = MODEL_SAVE_PATH) -> list:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor   = "val_accuracy",
            patience  = 8,              # stop after 8 epochs with no gain
            restore_best_weights = True,
            verbose   = 1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath         = save_path,
            monitor          = "val_accuracy",
            save_best_only   = True,
            verbose          = 1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 4,
            min_lr   = 1e-7,
            verbose  = 1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir   = "outputs/tb_logs",
            histogram_freq = 1,
        ),
    ]


# ─────────────────────────────────────────────
#  TRAINING FUNCTION
# ─────────────────────────────────────────────

def train(use_transfer: bool = USE_TRANSFER) -> tf.keras.callbacks.History:
    os.makedirs("outputs", exist_ok=True)

    # 1. Data
    train_gen, val_gen, class_names = build_generators(
        dataset_dir = DATASET_DIR,
        img_size    = IMG_SIZE,
        batch_size  = BATCH_SIZE,
    )
    num_classes = len(class_names)

    # 2. Model
    if use_transfer:
        model = build_transfer(num_classes)
        print("\n🔄  Using MobileNetV2 Transfer Learning")
    else:
        model = build_dcnn(num_classes)
        print("\n🔨  Using Custom DCNN")

    model = compile_model(model, learning_rate=LEARNING_RATE)
    model.summary()

    # 3. Train
    print(f"\n🚀  Training for up to {EPOCHS} epochs …\n")
    history = model.fit(
        train_gen,
        epochs            = EPOCHS,
        validation_data   = val_gen,
        callbacks         = get_callbacks(),
       # workers           = 4,          # parallel data loading threads
        #use_multiprocessing = False,
    )

    # 4. Save history for later plotting / analysis
    with open(HISTORY_PATH, "w") as f:
        json.dump({k: [float(v) for v in vals]
                   for k, vals in history.history.items()}, f, indent=2)

    # 5. Save class names
    with open("outputs/class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    print(f"\n✅  Best model saved  → {MODEL_SAVE_PATH}")
    print(f"   History saved     → {HISTORY_PATH}")
    return history


# ─────────────────────────────────────────────
#  PLOT LEARNING CURVES
# ─────────────────────────────────────────────

def plot_history(history=None, history_path: str = HISTORY_PATH):
    """
    Visualise training vs validation accuracy and loss.
    A gap between train and val lines means over-fitting.
    Curves converging = good generalisation.
    """
    if history is not None:
        hist = history.history
    else:
        with open(history_path) as f:
            hist = json.load(f)

    epochs_ran = range(1, len(hist["accuracy"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # ── Accuracy ──────────────────────
    ax1.plot(epochs_ran, hist["accuracy"],     label="Train Accuracy",  linewidth=2)
    ax1.plot(epochs_ran, hist["val_accuracy"], label="Val Accuracy",    linewidth=2, linestyle="--")
    ax1.set_title("Model Accuracy", fontsize=14)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # ── Loss ──────────────────────────
    ax2.plot(epochs_ran, hist["loss"],     label="Train Loss",  linewidth=2)
    ax2.plot(epochs_ran, hist["val_loss"], label="Val Loss",    linewidth=2, linestyle="--")
    ax2.set_title("Model Loss", fontsize=14)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.suptitle("Training History – Groundnut Disease DCNN", fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig("outputs/training_curves.png", bbox_inches="tight", dpi=120)
    plt.show()
    print("📈  Curves saved → outputs/training_curves.png")


if __name__ == "__main__":
    hist = train()
    plot_history(hist)
