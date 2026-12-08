"""Train a NEW CMNV2-style MobileNetV2 classifier on the RVF10K manifest.

The original src/cmnv2.py and existing model files are not modified.
Run from the repository root:
    python .\\src\\train_cmnv2_rvf10k.py

Expected manifest:
    dataset_manifest_rvf10k.csv
Labels: fake=0, real=1
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (
    Input, BatchNormalization, GlobalAveragePooling2D, Dense, Dropout
)
from tensorflow.keras.models import Model

PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT / "dataset_manifest_rvf10k.csv"

# New output folder. Existing checkpoints are left untouched.
OUT_DIR = PROJECT / "multi_model_results_rvf10k"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_PATH = OUT_DIR / f"cmnv2_rvf10k_{STAMP}_best.keras"
METRICS_PATH = OUT_DIR / f"cmnv2_rvf10k_{STAMP}_metrics.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_HEAD = 12
EPOCHS_FINE = 8
SEED = 42
LABEL_TO_ID = {"fake": 0, "real": 1}
CLASS_NAMES = ["fake", "real"]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
OUT_DIR.mkdir(parents=True, exist_ok=True)

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass


def load_manifest():
    if not MANIFEST.is_file():
        raise SystemExit(f"Manifest not found: {MANIFEST}")

    df = pd.read_csv(MANIFEST)
    required = {"path", "label", "split"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Manifest is missing columns: {sorted(missing)}")

    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["split"] = df["split"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(LABEL_TO_ID)].copy()
    df = df[df["path"].map(lambda p: Path(p).is_file())].copy()

    for split in ("train", "validation", "test"):
        part = df[df["split"] == split]
        counts = part["label"].value_counts().to_dict()
        if not all(label in counts for label in LABEL_TO_ID):
            raise SystemExit(f"Split '{split}' needs both classes. Found: {counts}")
        print(f"{split:10s}: {counts}")

    if df["path"].duplicated().any():
        raise SystemExit("Duplicate paths found in manifest; stopping safely.")

    print("\nClass mapping:", LABEL_TO_ID)
    print("Total valid images:", len(df))
    return df


def decode(path, label):
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return image, label


def augment(image, label):
    # Augmentation is applied only to training images.
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=12.0)
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
    image = tf.clip_by_value(image, 0.0, 255.0)
    image = preprocess_input(tf.cast(image, tf.float32))
    image.set_shape([*IMG_SIZE, 3])
    return image, label


def prepare_eval(image, label):
    image = tf.image.resize(image, IMG_SIZE)
    image = preprocess_input(tf.cast(image, tf.float32))
    image.set_shape([*IMG_SIZE, 3])
    return image, label


def make_dataset(frame, training=False):
    labels = frame["label"].map(LABEL_TO_ID).to_numpy(dtype=np.int32)
    paths = frame["path"].to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(augment if training else prepare_eval,
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_cmnv2():
    # Preserves the supplied CMNV2-style architecture: MobileNetV2 backbone
    # + BatchNormalization + GAP + Dense(128) + Dropout(0.5) + 2-class head.
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3),
    )
    base_model.trainable = False

    inputs = Input(shape=(*IMG_SIZE, 3), name="preprocessed_rgb")
    x = base_model(inputs, training=False)
    x = BatchNormalization()(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(2, activation="softmax", name="class_probabilities")(x)
    model = Model(inputs, outputs, name="cmnv2_rvf10k")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def make_callbacks():
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_loss", mode="min",
            save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=3,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=0.2,
            patience=2, min_lr=1e-7, verbose=1
        ),
    ]


def main():
    df = load_manifest()
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    train_counts = train_df["label"].value_counts()
    class_weights = {
        LABEL_TO_ID[label]: len(train_df) / (2.0 * int(train_counts[label]))
        for label in LABEL_TO_ID
    }

    print(f"\nTraining CMNV2 on RVF10K")
    print(f"New checkpoint: {MODEL_PATH}")
    print(f"New output folder: {OUT_DIR}")
    print("Old model files will not be changed.")

    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df)
    test_ds = make_dataset(test_df)

    model, backbone = build_cmnv2()
    model.summary()

    print("\nStage 1: train classification head")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        class_weight=class_weights,
        callbacks=make_callbacks(),
    )
    best_val_loss = float(min(history.history["val_loss"]))

    print("\nStage 2: fine-tune last 30 MobileNetV2 layers")
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers[-30:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                str(MODEL_PATH), monitor="val_loss", mode="min",
                save_best_only=True, verbose=1,
                initial_value_threshold=best_val_loss
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=3,
                restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", mode="min", factor=0.2,
                patience=2, min_lr=1e-7, verbose=1
            ),
        ],
    )

    best = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    probs = best.predict(test_ds, verbose=1)
    y_true = test_df["label"].map(LABEL_TO_ID).to_numpy(dtype=np.int32)
    y_pred = np.argmax(probs, axis=1)
    accuracy = float(np.mean(y_true == y_pred))

    print(f"\nTest accuracy: {accuracy:.4f}")
    print(classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
        digits=4, zero_division=0
    ))
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print("Confusion matrix (rows=true, cols=pred; fake, real):\n", matrix)

    metrics = {
        "model": "cmnv2",
        "architecture": "MobileNetV2 backbone with CMNV2-style classification head",
        "dataset": "RVF10K",
        "test_accuracy": accuracy,
        "class_mapping": LABEL_TO_ID,
        "confusion_matrix_fake_real": matrix.tolist(),
        "checkpoint": str(MODEL_PATH),
        "manifest": str(MANIFEST),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved NEW checkpoint: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()


