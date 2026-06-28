"""
============================================================
  GROUNDNUT DISEASE DETECTION – DATASET SETUP HELPER
============================================================
Downloads PlantVillage from Kaggle and organises folders.

Prerequisites
-------------
  pip install kaggle
  Place your kaggle.json in ~/.kaggle/  (get it from kaggle.com > Account > API)

Run:
  python setup_dataset.py
"""

import os
import shutil
import zipfile
import json
import random
from pathlib import Path

# ── Disease class mapping ────────────────────────────────────────────────────
# PlantVillage folder names  →  our simplified class names
# Groundnut-specific classes are listed first; the rest use peanut synonyms.
PLANTVILLAGE_CLASS_MAP = {
    # Peanut / Groundnut classes in PlantVillage
    "Peanut___Early_and_late_leaf_spot" : "Leaf_Spot",
    "Peanut___Rust"                     : "Rust",
    "Peanut___healthy"                  : "Healthy",

    # Fallback: use Tomato classes if peanut set is too small
    # Uncomment the lines below if you want to include tomato leaf diseases
    # "Tomato___Early_blight"             : "Early_Leaf_Blight",
    # "Tomato___Late_blight"              : "Leaf_Spot",
    # "Tomato___healthy"                  : "Healthy",
}

DATASET_ROOT = Path("data/dataset")
RAW_DIR      = Path("data/raw")


def download_from_kaggle():
    """
    Download PlantVillage dataset from Kaggle.
    Dataset: 'emmarex/plantdisease'  (or 'vipoooool/new-plant-diseases-dataset')
    """
    print("⬇️  Downloading PlantVillage dataset from Kaggle …")
    os.makedirs(RAW_DIR, exist_ok=True)
    os.system(
        f"kaggle datasets download -d 'vipoooool/new-plant-diseases-dataset' "
        f"--path {RAW_DIR} --unzip"
    )
    print("✅  Download complete.")


def organise_dataset(raw_dir: Path = RAW_DIR,
                     dst_dir: Path = DATASET_ROOT,
                     class_map: dict = PLANTVILLAGE_CLASS_MAP,
                     max_per_class: int = 1000):
    """
    Copy images from PlantVillage's flat folder structure into
    data/dataset/<ClassName>/ folders expected by ImageDataGenerator.

    max_per_class limits each class to avoid huge imbalance.
    """
    print("\n📂  Organising dataset …")
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    counts = {}
    for src_class, dst_class in class_map.items():
        src_paths = []
        # Search recursively for source folder
        for candidate in raw_dir.rglob(src_class):
            if candidate.is_dir():
                src_paths += list(candidate.glob("*.jpg")) + \
                             list(candidate.glob("*.JPG")) + \
                             list(candidate.glob("*.png"))

        if not src_paths:
            print(f"   ⚠️  Folder not found: {src_class}")
            continue

        dst_class_dir = dst_dir / dst_class
        dst_class_dir.mkdir(parents=True, exist_ok=True)

        random.shuffle(src_paths)
        copied = 0
        for img_path in src_paths[:max_per_class]:
            shutil.copy2(img_path, dst_class_dir / img_path.name)
            copied += 1

        counts[dst_class] = counts.get(dst_class, 0) + copied
        print(f"   {dst_class:<25} ← {src_class[:40]:<40}  ({copied} images)")

    print(f"\n✅  Dataset ready in {dst_dir}")
    print("\n   Final class counts:")
    for cls, n in sorted(counts.items(), key=lambda x: -x[1]):
        bar = "█" * (n // 50)
        print(f"   {cls:<25} {bar} {n}")

    # Save class names
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/class_names.json", "w") as f:
        json.dump(sorted(counts.keys()), f, indent=2)
    print("\n📄  outputs/class_names.json updated.")


def create_dummy_dataset(num_classes: int = 4, imgs_per_class: int = 20,
                         img_size: tuple = (224, 224)):
    """
    Creates a tiny synthetic dataset of random-colour images.
    Useful for testing the pipeline WITHOUT downloading real data.
    """
    import numpy as np
    from PIL import Image

    class_names = ["Healthy", "Leaf_Spot", "Rust", "Early_Leaf_Blight"][:num_classes]
    print(f"\n🧪  Creating dummy dataset ({imgs_per_class} imgs × {num_classes} classes) …")

    for cls in class_names:
        cls_dir = DATASET_ROOT / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(imgs_per_class):
            arr = np.random.randint(50, 220, (*img_size, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"{cls}_{i:04d}.jpg")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    print("✅  Dummy dataset created in", DATASET_ROOT)
    print("   (Replace with real leaf images for actual training)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["kaggle", "dummy"], default="dummy",
                        help="'kaggle' to download real data, 'dummy' to create test data")
    args = parser.parse_args()

    if args.mode == "kaggle":
        download_from_kaggle()
        organise_dataset()
    else:
        create_dummy_dataset()
