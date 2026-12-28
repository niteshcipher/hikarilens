import numpy as np

from src.history import PredictionHistoryStore
from src.models import build_custom_cnn
from src.registry import get_version_paths, list_versions, register_model_version, set_active_version


def test_history_store_crud_and_stats(tmp_path):
    store = PredictionHistoryStore(tmp_path / "test_history.db")
    assert store.get_stats()["total_predictions"] == 0

    id1 = store.add_record(
        source="pytest",
        filename="a.jpg",
        model_version="v1",
        predicted_class="star_photos",
        confidence=0.92,
        probabilities={"clear": 0.04, "cloudy": 0.01, "partly_cloudy": 0.03, "star_photos": 0.92},
        pollution_score=14.2,
        bortle_class=2,
        bortle_label="Typical truly dark site",
        sky_metrics={"mean_luminance": 8.0},
        latency_ms=42.5,
    )
    id2 = store.add_record(
        source="pytest",
        filename="b.jpg",
        model_version="v1",
        predicted_class="cloudy",
        confidence=0.81,
        probabilities={"clear": 0.05, "cloudy": 0.81, "partly_cloudy": 0.12, "star_photos": 0.02},
        pollution_score=68.4,
        bortle_class=6,
        bortle_label="Bright suburban sky",
        sky_metrics={"mean_luminance": 45.0},
        latency_ms=55.5,
    )

    items = store.list_records()
    assert len(items) == 2
    assert items[0]["id"] == id2  # newest first

    filtered = store.list_records(predicted_class="star_photos")
    assert len(filtered) == 1 and filtered[0]["id"] == id1

    stats = store.get_stats()
    assert stats["total_predictions"] == 2
    assert stats["by_class"]["star_photos"] == 1
    assert stats["by_class"]["cloudy"] == 1

    assert store.delete_record(id1) is True
    assert store.delete_record(99999) is False
    assert store.get_stats()["total_predictions"] == 1


def test_model_registry_versioning(tmp_path):
    models_dir = tmp_path / "models"
    reg_file = models_dir / "registry.json"
    model_file = tmp_path / "dummy.keras"
    model, _ = build_custom_cnn(input_shape=(64, 64, 3), num_classes=4)
    model.save(model_file)

    label_map = {"clear": 0, "cloudy": 1, "partly_cloudy": 2, "star_photos": 3}
    metrics = {"accuracy": 0.85, "precision_macro": 0.84, "recall_macro": 0.85, "f1_macro": 0.84}

    register_model_version(
        version="v1",
        model_path=model_file,
        label_map=label_map,
        architecture="custom_cnn",
        hyperparameters={"lr": 1e-3},
        metrics=metrics,
        img_size=(64, 64),
        models_dir=models_dir,
        registry_file=reg_file,
        sync_root_label_map=False,
    )
    register_model_version(
        version="v2",
        model_path=model_file,
        label_map=label_map,
        architecture="mobilenetv2",
        hyperparameters={"lr": 3e-4},
        metrics={**metrics, "accuracy": 0.91},
        img_size=(64, 64),
        models_dir=models_dir,
        registry_file=reg_file,
        sync_root_label_map=False,
    )

    reg = list_versions(reg_file)
    assert reg["active_version"] == "v2"
    assert set(reg["versions"].keys()) == {"v1", "v2"}

    set_active_version("v1", reg_file)
    paths = get_version_paths(models_dir=models_dir, registry_file=reg_file)
    assert paths["version"] == "v1"
    assert paths["model_path"].exists()
