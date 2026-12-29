"""Image cleaning, validation, deterministic stratified splitting, and TF pipelines."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from .config import (
    CLASSES,
    CLASS_TO_INDEX,
    IMG_SIZE,
    MIN_IMAGE_DIM,
    SEED,
    SUPPORTED_IMAGE_EXTS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_image_file(path: Path, min_dim: int = MIN_IMAGE_DIM) -> tuple[bool, str, tuple[int, int] | None]:
    """Validate an image file for readability, resolution, and non-blank content."""
    if not path.is_file():
        return False, "not_a_file", None
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
        return False, f"unsupported_ext:{path.suffix.lower()}", None
    try:
        if path.stat().st_size < 2048:
            return False, "too_small_bytes", None
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if min(w, h) < min_dim:
                return False, f"low_res:{w}x{h}", (w, h)
            arr = np.asarray(im, dtype=np.float32)
            if float(np.std(arr)) < 3.0:
                return False, "flat_image", (w, h)
            return True, "ok", (w, h)
    except Exception as exc:
        return False, f"corrupt:{exc.__class__.__name__}", None


def load_rgb_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes to an RGB uint8 numpy array with EXIF orientation."""
    import io

    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def prepare_image_for_model(img_rgb: np.ndarray, img_size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Resize RGB image to model input shape as float32 in [0, 255].

    Normalization ([-1, 1] for MobileNetV2, [0, 1] for Custom CNN, or built-in
    normalization for EfficientNetB0) lives inside each model graph so images
    are never double-rescaled.
    """
    if img_rgb is None or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image array with shape (H, W, 3).")
    resized = cv2.resize(img_rgb, (img_size[1], img_size[0]), interpolation=cv2.INTER_AREA)
    return np.expand_dims(resized.astype(np.float32), axis=0)


def create_stratified_splits(
    records: list[dict],
    output_csv: Path,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> pd.DataFrame:
    """Create reproducible stratified train/val/test split CSV."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No valid images found to split.")
    df["label_idx"] = df["class_name"].map(CLASS_TO_INDEX)

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=df["label_idx"],
    )
    relative_test = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_df["label_idx"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)
    return combined


def build_augmentation_layer(seed: int = SEED) -> tf.keras.Sequential:
    """Night-sky-safe data augmentation pipeline (keeps inputs in [0, 255])."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.08, fill_mode="reflect", seed=seed),
            tf.keras.layers.RandomTranslation(0.08, 0.08, fill_mode="reflect", seed=seed),
            tf.keras.layers.RandomZoom(0.15, fill_mode="reflect", seed=seed),
            tf.keras.layers.RandomContrast(0.15, seed=seed),
            tf.keras.layers.RandomBrightness(0.12, value_range=(0, 255), seed=seed),
        ],
        name="sky_augmentation",
    )


def _decode_and_resize(path: tf.Tensor, label: tf.Tensor, img_size: tuple[int, int]) -> tuple[tf.Tensor, tf.Tensor]:
    import tensorflow as tf

    raw = tf.io.read_file(path)
    # decode_image handles JPEG/PNG/BMP/GIF; fallback ensures static shape
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, img_size, method="area")
    img = tf.cast(img, tf.float32)  # range [0, 255]
    return img, label


def build_tf_dataset(
    splits_df: pd.DataFrame,
    split: str,
    batch_size: int = 32,
    img_size: tuple[int, int] = IMG_SIZE,
    augment: bool = False,
    seed: int = SEED,
    cache_in_memory: bool = True,
    shuffle: bool | None = None,
) -> tf.data.Dataset:
    """Build a fast tf.data.Dataset from splits CSV (handles WebP via PIL fallback if needed)."""
    import tensorflow as tf

    subset = splits_df[splits_df["split"] == split].reset_index(drop=True)
    paths = subset["filepath"].astype(str).tolist()
    labels = tf.keras.utils.to_categorical(subset["label_idx"].astype(int).tolist(), num_classes=len(CLASSES))

    # Filter WebP compatibility: decode_image in TF 2.20 doesn't always decode WebP natively.
    # Use a fast numpy-safe loader only if any WebP files exist in this split.
    has_webp = any(p.lower().endswith(".webp") for p in paths)
    if has_webp:
        def _py_load(path_bytes: bytes) -> np.ndarray:
            p = path_bytes.decode("utf-8")
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im = im.resize((img_size[1], img_size[0]), Image.Resampling.BILINEAR)
                return np.asarray(im, dtype=np.float32)

        def _load_fn(path: tf.Tensor, label: tf.Tensor):
            img = tf.numpy_function(_py_load, [path], tf.float32)
            img.set_shape([img_size[0], img_size[1], 3])
            return img, label
    else:
        def _load_fn(path: tf.Tensor, label: tf.Tensor):
            return _decode_and_resize(path, label, img_size)

    should_shuffle = (split == "train") if shuffle is None else shuffle
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if should_shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_load_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if cache_in_memory:
        ds = ds.cache()
    if split == "train" and augment:
        aug_layer = build_augmentation_layer(seed=seed)
        ds = ds.batch(batch_size)
        ds = ds.map(lambda x, y: (aug_layer(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)
