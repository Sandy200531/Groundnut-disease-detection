"""
============================================================
  GROUNDNUT DISEASE DETECTION - DATA PREPROCESSING MODULE
============================================================
Purpose : Load, augment, and prepare image data for training.
Author  : Your Name
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─────────────────────────────────────────────
#  CONFIGURATION  (edit these to match your setup)
# ─────────────────────────────────────────────
DATASET_DIR   = "data/dataset"   # root folder: data/dataset/ClassName/img.jpg
IMG_SIZE      = (224, 224)       # resize every image to 224×224 pixels
BATCH_SIZE    = 32
VALIDATION_SPLIT = 0.20          # 80 % train | 20 % validation
RANDOM_SEED   = 42

# ─────────────────────────────────────────────
#  STEP 1 – AUGMENTATION & NORMALISATION
# ─────────────────────────────────────────────
# Why augmentation?
#   Deep networks need thousands of examples to generalise well.
#   Augmentation creates artificial variants (flipped / rotated images)
#   so the model doesn't memorise the training set.

def build_generators(dataset_dir: str = DATASET_DIR,
                     img_size: tuple  = IMG_SIZE,
                     batch_size: int  = BATCH_SIZE,
                     val_split: float = VALIDATION_SPLIT):
    """
    Returns (train_gen, val_gen, class_names).

    train_gen  – augmented generator for training
    val_gen    – plain (no augmentation) generator for validation
    class_names – list of class label strings inferred from sub-folders
    """

    # --- Training generator: augmentation ON ---
    train_datagen = ImageDataGenerator(
        rescale            = 1.0 / 255,   # pixel values → [0, 1]
        rotation_range     = 30,           # random rotate ±30°
        width_shift_range  = 0.15,
        height_shift_range = 0.15,
        shear_range        = 0.10,
        zoom_range         = 0.20,
        brightness_range   = [0.8, 1.2],  # simulate lighting changes
        horizontal_flip    = True,
        vertical_flip      = False,
        fill_mode          = "nearest",
        validation_split   = val_split,
    )

    # --- Validation generator: ONLY normalisation (no augmentation) ---
    val_datagen = ImageDataGenerator(
        rescale          = 1.0 / 255,
        validation_split = val_split,
    )

    train_gen = train_datagen.flow_from_directory(
        dataset_dir,
        target_size  = img_size,
        batch_size   = batch_size,
        class_mode   = "categorical",   # one-hot encoded labels
        subset       = "training",
        seed         = RANDOM_SEED,
        shuffle      = True,
    )

    val_gen = val_datagen.flow_from_directory(
        dataset_dir,
        target_size  = img_size,
        batch_size   = batch_size,
        class_mode   = "categorical",
        subset       = "validation",
        seed         = RANDOM_SEED,
        shuffle      = False,
    )

    class_names = list(train_gen.class_indices.keys())
    print(f"\n✅  Classes found  : {class_names}")
    print(f"   Training images : {train_gen.samples}")
    print(f"   Validation imgs : {val_gen.samples}")
    print(f"   Batch size      : {batch_size}")

    return train_gen, val_gen, class_names


# ─────────────────────────────────────────────
#  STEP 2 – VISUALISE A SAMPLE BATCH
# ─────────────────────────────────────────────

def visualise_samples(generator, class_names: list, n: int = 9):
    """
    Plot the first n images from a generator with their class labels.
    Useful to sanity-check that images and labels are correctly paired.
    """
    images, labels = next(generator)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    axes = axes.flatten()

    for i in range(min(n, len(images))):
        axes[i].imshow(images[i])
        label_idx  = np.argmax(labels[i])
        axes[i].set_title(class_names[label_idx], fontsize=11)
        axes[i].axis("off")

    plt.suptitle("Sample Augmented Training Images", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("outputs/sample_images.png", bbox_inches="tight", dpi=120)
    plt.show()
    print("📷  Sample grid saved → outputs/sample_images.png")


# ─────────────────────────────────────────────
#  STEP 3 – CLASS DISTRIBUTION BAR CHART
# ─────────────────────────────────────────────

def plot_class_distribution(dataset_dir: str = DATASET_DIR):
    """
    Bar chart showing how many images exist per class.
    Imbalanced classes → model biased toward majority class.
    """
    counts, classes = [], []
    for cls in sorted(os.listdir(dataset_dir)):
        cls_path = os.path.join(dataset_dir, cls)
        if os.path.isdir(cls_path):
            n = len([f for f in os.listdir(cls_path)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            counts.append(n)
            classes.append(cls)

    plt.figure(figsize=(10, 5))
    bars = plt.bar(classes, counts, color="steelblue", edgecolor="black")
    plt.bar_label(bars, padding=3)
    plt.xlabel("Disease Class")
    plt.ylabel("Number of Images")
    plt.title("Class Distribution in Dataset")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig("outputs/class_distribution.png", dpi=120)
    plt.show()
    print("📊  Class distribution saved → outputs/class_distribution.png")


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    train_gen, val_gen, class_names = build_generators()
    visualise_samples(train_gen, class_names)
    plot_class_distribution()
