# hikarilens

AI-powered **night sky analyzer** that classifies sky conditions, estimates real photometric light pollution on the Bortle scale (1–9), and visualizes model attention with Grad-CAM.

## Features
- **4-class sky classification:** `clear`, `cloudy`, `partly_cloudy`, `star_photos` using fine-tuned **EfficientNetB0** (`models/v1/`, **73.52% accuracy**, **0.7344 macro F1**, **0.9314 ROC-AUC** on 472 held-out test images)
- **Real sky-brightness light pollution estimation:** linear luminance, zenith-vs-horizon glow ratio, glare %, amber skyglow index, and pinpoint star count mapped to a **0–100 Pollution Index** and **Bortle Class (1–9)**
- **Grad-CAM explainability:** highlights the sky/cloud regions driving each prediction
- **Responsive web UI (`app.py`):** full-screen dark celestial theme with top navigation (**Home**, **Analyze**, **Results**, **History**, **Help**), mobile/tablet responsive
- **FastAPI backend (`api/main.py`):** REST endpoints for prediction, Grad-CAM, model metrics/versions, and SQLite prediction history
- **Production tooling:** model version registry (`src/registry.py`), SQLite history (`src/history.py`), `Dockerfile` / `docker-compose.yml`, and `pytest` suite (`tests/`)

## Quick Start

```bash
pip install -r requirements.txt

# Run web app (Streamlit)
streamlit run app.py

# Or run REST API (FastAPI)
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Run tests
pytest -v
```

## Architecture Comparison (Held-Out Test Set, `n=472`)
| Architecture | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetB0** (`v1`, fine-tuned) | **73.52%** | **0.7408** | **0.7343** | **0.7344** | **0.9314** |
| EfficientNetB0 (frozen baseline) | 69.28% | 0.6984 | 0.6916 | 0.6909 | 0.9189 |
| MobileNetV2 (frozen baseline) | 67.80% | 0.6794 | 0.6749 | 0.6690 | 0.8993 |
| Custom CNN (from scratch) | 25.00% | 0.0625 | 0.2500 | 0.1000 | 0.6576 |

## Project Structure
```
app.py                  # Responsive Streamlit web app entry point
ui/                     # Pages & celestial dark theme
src/                    # Preprocessing, models, evaluation, Grad-CAM, pollution, registry, history
api/main.py             # FastAPI REST API
scripts/                # Dataset cleaning & training/tuning pipeline
models/v1/              # Active trained EfficientNetB0 artifact & metrics
reports/                # Confusion matrix, curves, comparison & Grad-CAM charts
tests/                  # Automated pytest suite
Dockerfile              # Container image for UI & API
docker-compose.yml      # Full-stack Compose setup
```
