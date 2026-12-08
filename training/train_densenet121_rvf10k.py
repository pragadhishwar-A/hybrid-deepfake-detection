from pathlib import Path
from datetime import datetime
import json
import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# DenseNet121 RVF10K training
# Keeps all previous model files untouched.
# ============================================================
PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT / "dataset_manifest_rvf10k.csv"
OUTPUT_DIR = PROJECT / "multi_model_results_rvf10k" / "densenet121"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
HEAD_EPOCHS = 12
FINE_TUNE_EPOCHS = 8
SEED = 42
CLASS_NAMES = ["fake", "real"]  # label mapping: fake=0, real=1

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

if not MANIFEST.exists():
    raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

df = pd.read_csv(MANIFEST)
required = {"path", "label", "split"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Manifest missing columns: {sorted(missing)}")

df["path"] = df["path"].astype(str)
df["label"] = df["label"].astype(str).str.lower().str.strip()
df["split"] = df["split"].astype(str).str.lower().str.strip()

label_map = {"fake": 0, "real": 1}
if not set(df["label"].unique()).issubset(label_map):
    raise ValueError(f"Unexpected labels: {sorted(df['label'].unique())}")

for split_name in ("train", "validation", "test"):
    if split_name not in set(df["split"]):
        raise ValueError(f"Manifest does not contain split '{split_name}'")

# Fail early if manifest paths do not exist.
missing_paths = [p for p in df["path"] if not Path(p).is_file()]
if missing_paths:
    raise FileNotFoundError(
        f"{len(missing_paths)} manifest image paths are missing. "
        f"Example: {missing_paths[0]}"
    )

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"].isin(["validation", "val"])].copy()
test_df = df[df["split"] == "test"].copy()

if val_df.empty:
    raise ValueError("No validation rows found. Expected split='validation'.")

for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
    print(f"\n{name.upper()} counts:")
    print(part["label"].value_counts().to_string())

def decode_resize(path, label):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32)
    image = tf.keras.applications.densenet.preprocess_input(image)
    return image, label

def make_dataset(part, training=False):
    paths = part["path"].to_numpy(dtype=str)
    labels = part["label"].map(label_map).to_numpy(dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(
            buffer_size=min(len(part), 4000),
            seed=SEED,
            reshuffle_each_iteration=True,
        )
    ds = ds.map(decode_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)
test_ds = make_dataset(test_df)

# Compute balanced class weights from training labels.
y_train = train_df["label"].map(label_map).to_numpy()
classes = np.array([0, 1])
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
print("\nClass weights:", class_weights)

# Build DenseNet121 classifier.
base = tf.keras.applications.DenseNet121(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
)
base.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="image")
x = base(inputs, training=False)
x = tf.keras.layers.BatchNormalization(name="head_batch_norm")(x)
x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
x = tf.keras.layers.Dense(128, activation="relu", name="dense_128")(x)
x = tf.keras.layers.Dropout(0.4, name="dropout")(x)
outputs = tf.keras.layers.Dense(2, activation="softmax", name="class_output")(x)
model = tf.keras.Model(inputs, outputs, name="DenseNet121_RVF10K")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
best_path = OUTPUT_DIR / f"densenet121_rvf10k_{stamp}_best.keras"
metrics_path = OUTPUT_DIR / f"densenet121_rvf10k_{stamp}_metrics.json"
history_path = OUTPUT_DIR / f"densenet121_rvf10k_{stamp}_history.json"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    ),
]

print("\n========== PHASE 1: Train classifier head ==========")
history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HEAD_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1,
)

print("\n========== PHASE 2: Fine-tune last DenseNet121 layers ==========")
# Unfreeze only the last 30 layers; keep BatchNorm layers frozen for stability.
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1,
)

# Evaluate best checkpoint on held-out test split.
print("\n========== FINAL TEST EVALUATION ==========")
best_model = tf.keras.models.load_model(str(best_path), compile=False)
y_true = test_df["label"].map(label_map).to_numpy(dtype=np.int32)
probabilities = best_model.predict(test_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

accuracy = float(accuracy_score(y_true, y_pred))
report = classification_report(
    y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
    output_dict=True, zero_division=0
)
matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

print(f"\nTest accuracy: {accuracy:.4f}")
print(classification_report(
    y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
))
print("Confusion matrix (rows=true, columns=predicted; fake, real):")
print(np.array(matrix))

history_data = {
    "head": {k: [float(v) for v in vals] for k, vals in history_head.history.items()},
    "fine_tune": {k: [float(v) for v in vals] for k, vals in history_fine.history.items()},
}
history_path.write_text(json.dumps(history_data, indent=2), encoding="utf-8")

metrics = {
    "model": "DenseNet121",
    "dataset_manifest": str(MANIFEST),
    "checkpoint": str(best_path),
    "class_mapping": {"fake": 0, "real": 1},
    "test_accuracy": accuracy,
    "classification_report": report,
    "confusion_matrix_rows_true_cols_pred_fake_real": matrix,
    "test_samples": int(len(test_df)),
    "timestamp": stamp,
}
metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

print("\nSaved NEW checkpoint:", best_path)
print("Saved metrics:", metrics_path)
print("Saved history:", history_path)

