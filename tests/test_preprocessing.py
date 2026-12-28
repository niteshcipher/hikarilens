import numpy as np
import pandas as pd
import pytest

from src.config import CLASSES, IMG_SIZE
from src.preprocessing import create_stratified_splits, inspect_image_file, prepare_image_for_model


def test_prepare_image_for_model_shape_and_range():
    img = np.random.randint(0, 256, size=(300, 400, 3), dtype=np.uint8)
    batch = prepare_image_for_model(img, IMG_SIZE)
    assert batch.shape == (1, IMG_SIZE[0], IMG_SIZE[1], 3)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 255.0


def test_prepare_image_rejects_invalid_shape():
    gray = np.zeros((100, 100), dtype=np.uint8)
    with pytest.raises(ValueError):
        prepare_image_for_model(gray, IMG_SIZE)


def test_inspect_image_rejects_tiny_and_flat(tmp_path):
    import cv2

    tiny_path = tmp_path / "tiny.jpg"
    cv2.imwrite(str(tiny_path), np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    ok, reason, _ = inspect_image_file(tiny_path, min_dim=200)
    assert not ok
    assert "low_res" in reason or "too_small" in reason

    flat_path = tmp_path / "flat.png"
    cv2.imwrite(str(flat_path), np.full((256, 256, 3), 120, dtype=np.uint8))
    ok, reason, _ = inspect_image_file(flat_path, min_dim=200)
    assert not ok
    assert reason in ("flat_image", "too_small_bytes")


def test_create_stratified_splits_is_balanced_and_disjoint(tmp_path):
    records = [
        {"filepath": f"/fake/{cls}/{i}.jpg", "class_name": cls, "width": 640, "height": 480, "sha256": f"{cls}_{i}"}
        for cls in CLASSES
        for i in range(40)
    ]
    out_csv = tmp_path / "splits.csv"
    df = create_stratified_splits(records, out_csv)
    assert out_csv.exists()
    assert len(df) == 160
    assert df["sha256"].nunique() == 160
    assert set(df["split"].unique()) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        counts = df[df["split"] == split]["class_name"].value_counts()
        assert len(counts) == len(CLASSES)
        assert counts.max() - counts.min() <= 1
