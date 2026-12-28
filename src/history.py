"""SQLite prediction history store for API and Streamlit UI."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import HISTORY_DB


class PredictionHistoryStore:
    def __init__(self, db_path: Path = HISTORY_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    filename TEXT,
                    model_version TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    pollution_score REAL NOT NULL,
                    bortle_class INTEGER NOT NULL,
                    bortle_label TEXT NOT NULL,
                    sky_metrics_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        *,
        source: str,
        filename: str | None,
        model_version: str,
        predicted_class: str,
        confidence: float,
        probabilities: dict[str, float],
        pollution_score: float,
        bortle_class: int,
        bortle_label: str,
        sky_metrics: dict,
        latency_ms: float,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, source, filename, model_version,
                    predicted_class, confidence, probabilities_json,
                    pollution_score, bortle_class, bortle_label,
                    sky_metrics_json, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    source,
                    filename,
                    model_version,
                    predicted_class,
                    float(confidence),
                    json.dumps(probabilities),
                    float(pollution_score),
                    int(bortle_class),
                    bortle_label,
                    json.dumps(sky_metrics),
                    float(latency_ms),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "source": row["source"],
            "filename": row["filename"],
            "model_version": row["model_version"],
            "predicted_class": row["predicted_class"],
            "confidence": round(row["confidence"], 4),
            "probabilities": json.loads(row["probabilities_json"]),
            "pollution_score": round(row["pollution_score"], 2),
            "bortle_class": row["bortle_class"],
            "bortle_label": row["bortle_label"],
            "sky_metrics": json.loads(row["sky_metrics_json"]),
            "latency_ms": round(row["latency_ms"], 2),
        }

    def list_records(
        self,
        limit: int = 50,
        offset: int = 0,
        predicted_class: str | None = None,
    ) -> list[dict]:
        query = "SELECT * FROM predictions"
        params: list = []
        if predicted_class:
            query += " WHERE predicted_class = ?"
            params.append(predicted_class)
        query += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
            if total == 0:
                return {
                    "total_predictions": 0,
                    "by_class": {},
                    "avg_confidence": 0.0,
                    "avg_pollution_score": 0.0,
                    "avg_latency_ms": 0.0,
                }
            agg = conn.execute(
                """
                SELECT AVG(confidence) AS avg_conf,
                       AVG(pollution_score) AS avg_pol,
                       AVG(latency_ms) AS avg_lat
                FROM predictions
                """
            ).fetchone()
            cls_rows = conn.execute(
                "SELECT predicted_class, COUNT(*) AS c FROM predictions GROUP BY predicted_class"
            ).fetchall()
        return {
            "total_predictions": int(total),
            "by_class": {r["predicted_class"]: int(r["c"]) for r in cls_rows},
            "avg_confidence": round(float(agg["avg_conf"]), 4),
            "avg_pollution_score": round(float(agg["avg_pol"]), 2),
            "avg_latency_ms": round(float(agg["avg_lat"]), 2),
        }

    def delete_record(self, record_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM predictions WHERE id = ?", (int(record_id),))
            conn.commit()
            return cur.rowcount > 0
