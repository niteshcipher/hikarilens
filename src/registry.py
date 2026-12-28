"""Lightweight file-based model version registry (models/vN/ + registry.json)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .config import MODELS_DIR, REGISTRY_FILE, ROOT_LABEL_MAP


def _load_registry(registry_file: Path = REGISTRY_FILE) -> dict:
    if registry_file.exists():
        with open(registry_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"active_version": None, "versions": {}}


def _save_registry(data: dict, registry_file: Path = REGISTRY_FILE) -> None:
    registry_file.parent.mkdir(parents=True, exist_ok=True)
    with open(registry_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def next_version_name(registry_file: Path = REGISTRY_FILE) -> str:
    reg = _load_registry(registry_file)
    nums = []
    for ver in reg.get("versions", {}):
        if ver.startswith("v") and ver[1:].isdigit():
            nums.append(int(ver[1:]))
    return f"v{(max(nums) + 1) if nums else 1}"


def register_model_version(
    version: str,
    model_path: Path,
    label_map: dict[str, int],
    architecture: str,
    hyperparameters: dict,
    metrics: dict,
    img_size: tuple[int, int],
    extra_artifacts: dict[str, Path] | None = None,
    activate: bool = True,
    models_dir: Path = MODELS_DIR,
    registry_file: Path = REGISTRY_FILE,
    sync_root_label_map: bool = True,
) -> dict:
    ver_dir = models_dir / version
    ver_dir.mkdir(parents=True, exist_ok=True)

    dest_model = ver_dir / f"model{model_path.suffix}"
    if model_path.resolve() != dest_model.resolve():
        shutil.copy2(model_path, dest_model)

    with open(ver_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    with open(ver_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if extra_artifacts:
        for name, src_path in extra_artifacts.items():
            if src_path and Path(src_path).exists():
                dest = ver_dir / Path(src_path).name
                if Path(src_path).resolve() != dest.resolve():
                    shutil.copy2(src_path, dest)

    metadata = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "architecture": architecture,
        "img_size": list(img_size),
        "model_file": str(dest_model.name),
        "label_map_file": "label_map.json",
        "metrics_file": "metrics.json",
        "hyperparameters": hyperparameters,
        "summary_metrics": {
            "accuracy": metrics.get("accuracy"),
            "precision_macro": metrics.get("precision_macro"),
            "recall_macro": metrics.get("recall_macro"),
            "f1_macro": metrics.get("f1_macro"),
        },
    }
    with open(ver_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    reg = _load_registry(registry_file)
    reg["versions"][version] = metadata
    if activate:
        reg["active_version"] = version
        if sync_root_label_map:
            with open(ROOT_LABEL_MAP, "w", encoding="utf-8") as f:
                json.dump(label_map, f, indent=2)
    _save_registry(reg, registry_file)
    return metadata


def list_versions(registry_file: Path = REGISTRY_FILE) -> dict:
    return _load_registry(registry_file)


def set_active_version(version: str, registry_file: Path = REGISTRY_FILE) -> dict:
    reg = _load_registry(registry_file)
    if version not in reg.get("versions", {}):
        raise KeyError(f"Model version '{version}' is not registered.")
    reg["active_version"] = version
    _save_registry(reg, registry_file)
    return reg["versions"][version]


def get_version_paths(version: str | None = None, models_dir: Path = MODELS_DIR, registry_file: Path = REGISTRY_FILE) -> dict:
    reg = _load_registry(registry_file)
    ver = version or reg.get("active_version")
    if not ver or ver not in reg.get("versions", {}):
        raise FileNotFoundError("No active registered model version found.")
    meta = reg["versions"][ver]
    ver_dir = models_dir / ver
    return {
        "version": ver,
        "dir": ver_dir,
        "model_path": ver_dir / meta["model_file"],
        "label_map_path": ver_dir / meta["label_map_file"],
        "metrics_path": ver_dir / meta["metrics_file"],
        "metadata": meta,
    }
