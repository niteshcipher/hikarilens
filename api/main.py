"""HikariLens FastAPI REST API backend.

Endpoints:
  GET  /health                  - Liveness & loaded model status
  GET  /model/info              - Active model version, architecture, hyperparameters
  GET  /models/versions         - List all registered model versions
  POST /models/{version}/activate - Switch active model version
  GET  /metrics                 - Active model evaluation metrics & confusion matrix
  POST /predict                 - Classify sky image + sky-brightness pollution analysis
  POST /predict/gradcam         - Classify + return Grad-CAM overlay (base64 PNG)
  GET  /history                 - Paginated SQLite prediction history
  GET  /history/stats           - Aggregate prediction statistics
  DELETE /history/{record_id}   - Delete a prediction history record
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import MAX_UPLOAD_MB
from src.gradcam import compute_gradcam_heatmap, encode_rgb_to_png_base64, overlay_gradcam, summarize_heatmap_focus
from src.history import PredictionHistoryStore
from src.pollution import estimate_light_pollution
from src.preprocessing import load_rgb_image_bytes, prepare_image_for_model
from src.registry import get_version_paths, list_versions, set_active_version


class ModelState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.version: str | None = None
        self.model: tf.keras.Model | None = None
        self.label_map: dict[str, int] = {}
        self.index_to_class: dict[int, str] = {}
        self.metadata: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.img_size: tuple[int, int] = (160, 160)

    def load(self, version: str | None = None) -> None:
        with self._lock:
            paths = get_version_paths(version)
            model = tf.keras.models.load_model(paths["model_path"], compile=False)
            with open(paths["label_map_path"], "r", encoding="utf-8") as f:
                label_map = json.load(f)
            metrics = {}
            if paths["metrics_path"].exists():
                with open(paths["metrics_path"], "r", encoding="utf-8") as f:
                    metrics = json.load(f)
            self.version = paths["version"]
            self.model = model
            self.label_map = label_map
            self.index_to_class = {int(v): k for k, v in label_map.items()}
            self.metadata = paths["metadata"]
            self.metrics = metrics
            sz = paths["metadata"].get("img_size", [160, 160])
            self.img_size = (int(sz[0]), int(sz[1]))

    def ensure_loaded(self) -> None:
        if self.model is None:
            self.load()


state = ModelState()
history_store = PredictionHistoryStore()

app = FastAPI(
    title="HikariLens API",
    description="Night sky classification, sky-brightness light pollution estimation, and Grad-CAM explainability.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionResponse(BaseModel):
    history_id: int
    model_version: str
    architecture: str | None = None
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    pollution_analysis: dict[str, Any]
    latency_ms: float


class GradCAMResponse(PredictionResponse):
    gradcam_png_base64: str
    gradcam_summary: dict[str, Any]


async def _read_upload_rgb(file: UploadFile) -> np.ndarray:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"Unsupported content type: {file.content_type}")
    raw = await file.read()
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds maximum size of {MAX_UPLOAD_MB} MB.")
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return load_rgb_image_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def _run_inference(img_rgb: np.ndarray, filename: str | None, with_gradcam: bool = False) -> dict[str, Any]:
    try:
        state.ensure_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    t0 = time.perf_counter()
    batch = prepare_image_for_model(img_rgb, state.img_size)
    heatmap = None
    if with_gradcam:
        heatmap, pred_idx, probs_arr = compute_gradcam_heatmap(state.model, batch)
    else:
        probs_arr = state.model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs_arr))

    predicted_class = state.index_to_class[pred_idx]
    confidence = float(probs_arr[pred_idx])
    probabilities = {
        state.index_to_class[i]: round(float(probs_arr[i]), 4)
        for i in range(len(probs_arr))
    }

    pollution = estimate_light_pollution(img_rgb, class_probabilities=probabilities)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    record_id = history_store.add_record(
        source="api",
        filename=filename,
        model_version=state.version or "unknown",
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        pollution_score=pollution["pollution_score"],
        bortle_class=pollution["bortle_class"],
        bortle_label=pollution["bortle_label"],
        sky_metrics=pollution["sky_metrics"],
        latency_ms=latency_ms,
    )

    result: dict[str, Any] = {
        "history_id": record_id,
        "model_version": state.version,
        "architecture": state.metadata.get("architecture"),
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "probabilities": probabilities,
        "pollution_analysis": pollution,
        "latency_ms": round(latency_ms, 2),
    }

    if with_gradcam and heatmap is not None:
        overlay = overlay_gradcam(img_rgb, heatmap, alpha=0.42)
        result["gradcam_png_base64"] = encode_rgb_to_png_base64(overlay)
        result["gradcam_summary"] = summarize_heatmap_focus(heatmap)

    return result


@app.on_event("startup")
def _startup() -> None:
    try:
        state.load()
    except FileNotFoundError:
        # Allow server to start cleanly before a model is registered
        pass


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": state.model is not None,
        "active_version": state.version,
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    try:
        state.ensure_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "version": state.version,
        "metadata": state.metadata,
        "classes": state.index_to_class,
    }


@app.get("/models/versions")
def model_versions() -> dict[str, Any]:
    return list_versions()


@app.post("/models/{version}/activate")
def activate_model(version: str) -> dict[str, Any]:
    try:
        meta = set_active_version(version)
        state.load(version)
        return {"active_version": version, "metadata": meta}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    try:
        state.ensure_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"version": state.version, "metrics": state.metrics}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    img_rgb = await _read_upload_rgb(file)
    return _run_inference(img_rgb, filename=file.filename, with_gradcam=False)


@app.post("/predict/gradcam", response_model=GradCAMResponse)
async def predict_gradcam(file: UploadFile = File(...)) -> dict[str, Any]:
    img_rgb = await _read_upload_rgb(file)
    return _run_inference(img_rgb, filename=file.filename, with_gradcam=True)


@app.get("/history")
def get_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    predicted_class: str | None = Query(default=None),
) -> dict[str, Any]:
    items = history_store.list_records(limit=limit, offset=offset, predicted_class=predicted_class)
    return {"count": len(items), "items": items}


@app.get("/history/stats")
def get_history_stats() -> dict[str, Any]:
    return history_store.get_stats()


@app.delete("/history/{record_id}")
def delete_history_record(record_id: int) -> dict[str, Any]:
    deleted = history_store.delete_record(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"History record {record_id} not found.")
    return {"deleted": True, "id": record_id}
