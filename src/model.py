"""
============================================================
  GROUNDNUT DISEASE DETECTION - MODEL BUILDING MODULE
============================================================
Defines two architectures:
  1. build_dcnn()       – custom lightweight DCNN (train from scratch)
  2. build_transfer()   – MobileNetV2 transfer learning (recommended)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2


# ─────────────────────────────────────────────
#  ARCHITECTURE 1 – Custom DCNN
# ─────────────────────────────────────────────
# Layer design rationale
# ───────────────────────────────────────────────────────────
# Conv2D       – learns spatial features (edges, textures, patterns)
# BatchNorm    – stabilises training, allows higher learning rates
# MaxPooling   – reduces spatial dimensions, retains dominant features
# Dropout      – randomly zeros neurons during training to prevent
#                 over-fitting (model memorising training data)
# Dense        – fully connected classifier head
# Softmax      – converts raw scores → class probabilities (sum = 1)
# ─────────────────────────────────────────────

def build_dcnn(num_classes: int, input_shape: tuple = (224, 224, 3)) -> tf.keras.Model:
    """
    Custom Deep CNN.

    Parameters
    ----------
    num_classes  : number of disease categories
    input_shape  : (height, width, channels)

    Returns
    -------
    Compiled Keras Model
    """

    model = models.Sequential(name="Groundnut_DCNN")

    # ── Block 1 ────────────────────────────────────
    model.add(layers.Input(shape=input_shape))

    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Block 2 ────────────────────────────────────
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Block 3 ────────────────────────────────────
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.40))

    # ── Block 4 ────────────────────────────────────
    model.add(layers.Conv2D(256, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.40))

    # ── Classifier Head ────────────────────────────
    model.add(layers.GlobalAveragePooling2D())   # replaces Flatten → fewer params
    model.add(layers.Dense(512, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.50))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


# ─────────────────────────────────────────────
#  ARCHITECTURE 2 – Transfer Learning (MobileNetV2)
# ─────────────────────────────────────────────
# Transfer learning re-uses weights pre-trained on ImageNet (1.2 M images,
# 1000 classes).  We freeze the base, train only our new head, then optionally
# fine-tune the top convolutional blocks.
#
# Why MobileNetV2?
#   Accurate, lightweight, runs well even on CPU / low-RAM machines.

def build_transfer(num_classes: int, input_shape: tuple = (224, 224, 3),
                   fine_tune_at: int = 100) -> tf.keras.Model:
    """
    MobileNetV2 transfer-learning model.

    Parameters
    ----------
    num_classes  : number of disease categories
    input_shape  : (H, W, C) – must be ≥ 96×96
    fine_tune_at : unfreeze layers from this index onward (set 0 to freeze all)

    Returns
    -------
    Keras Model (not yet compiled)
    """

    base_model = MobileNetV2(
        input_shape = input_shape,
        include_top = False,       # drop the original 1000-class head
        weights     = "imagenet",
    )

    # Freeze base so pre-trained weights are preserved during initial training
    base_model.trainable = False

    inputs  = tf.keras.Input(shape=input_shape)
    x       = base_model(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.Dropout(0.40)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="Groundnut_MobileNetV2")

    # Optional: unfreeze upper blocks for fine-tuning
    if fine_tune_at > 0:
        base_model.trainable = True
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    return model


# ─────────────────────────────────────────────
#  COMPILE HELPER
# ─────────────────────────────────────────────

def compile_model(model: tf.keras.Model,
                  learning_rate: float = 1e-3) -> tf.keras.Model:
    """
    Attach optimiser, loss, and metrics.

    Adam     – adaptive learning rate, works well out of the box
    CCE loss – standard loss for multi-class one-hot problems
    """
    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy",
                     tf.keras.metrics.Precision(name="precision"),
                     tf.keras.metrics.Recall(name="recall")],
    )
    return model


if __name__ == "__main__":
    NUM_CLASSES = 4   # adjust to your dataset

    print("=" * 55)
    print("  Custom DCNN Summary")
    print("=" * 55)
    dcnn = build_dcnn(NUM_CLASSES)
    dcnn.summary()

    print("\n" + "=" * 55)
    print("  Transfer Learning (MobileNetV2) Summary")
    print("=" * 55)
    transfer = build_transfer(NUM_CLASSES)
    transfer.summary()
