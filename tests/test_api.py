import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app, history_store, state
from src.history import PredictionHistoryStore
from src.models import build_custom_cnn


def _make_test_jpeg_bytes() -> bytes:
    img = np.random.randint(0, 255, size=(240, 320, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    return buf.getvalue()


def _configure_temp_state(tmp_path):
    # Use active registered model if present, otherwise a fast tiny CNN
    if state.model is None:
        try:
            state.load()
        except FileNotFoundError:
            model, _ = build_custom_cnn(input_shape=(160, 160, 3), num_classes=4)
            state.model = model
            state.version = "v_test"
            state.label_map = {"clear": 0, "cloudy": 1, "partly_cloudy": 2, "star_photos": 3}
            state.index_to_class = {0: "clear", 1: "cloudy", 2: "partly_cloudy", 3: "star_photos"}
            state.metadata = {"architecture": "custom_cnn", "img_size": [160, 160]}
            state.metrics = {"accuracy": 0.9}
            state.img_size = (160, 160)

    # Isolate SQLite history DB per test
    temp_store = PredictionHistoryStore(tmp_path / "api_history.db")
    history_store.db_path = temp_store.db_path


def test_health_and_model_endpoints(tmp_path):
    orig_db = history_store.db_path
    try:
        _configure_temp_state(tmp_path)
        client = TestClient(app)
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert r.json()["model_loaded"] is True

        r_info = client.get("/model/info")
        assert r_info.status_code == 200
        assert "version" in r_info.json()

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
    finally:
        history_store.db_path = orig_db


def test_predict_gradcam_and_history_endpoints(tmp_path):
    orig_db = history_store.db_path
    try:
        _configure_temp_state(tmp_path)
        client = TestClient(app)
        img_bytes = _make_test_jpeg_bytes()

        r_pred = client.post("/predict", files={"file": ("sky.jpg", img_bytes, "image/jpeg")})
        assert r_pred.status_code == 200
        body = r_pred.json()
        assert body["predicted_class"] in {"clear", "cloudy", "partly_cloudy", "star_photos"}
        assert 0.0 <= body["confidence"] <= 1.0
        assert "pollution_score" in body["pollution_analysis"]
        assert "bortle_class" in body["pollution_analysis"]
        hid = body["history_id"]

        r_cam = client.post("/predict/gradcam", files={"file": ("sky.jpg", img_bytes, "image/jpeg")})
        assert r_cam.status_code == 200
        cam_body = r_cam.json()
        assert len(cam_body["gradcam_png_base64"]) > 100
        assert "focus_region" in cam_body["gradcam_summary"]

        r_hist = client.get("/history")
        assert r_hist.status_code == 200
        assert r_hist.json()["count"] == 2

        r_stats = client.get("/history/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["total_predictions"] == 2

        r_del = client.delete(f"/history/{hid}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True

        # Reject non-image uploads cleanly
        r_bad = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
        assert r_bad.status_code == 400
    finally:
        history_store.db_path = orig_db
