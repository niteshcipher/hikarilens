from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
REGISTRY_FILE = MODELS_DIR / "registry.json"
SPLITS_FILE = DATA_DIR / "splits.csv"
HISTORY_DB = DATA_DIR / "history.db"
ROOT_LABEL_MAP = BASE_DIR / "label_map.json"

# Canonical sorted class list matching alphabetical folder order
CLASSES = ["clear", "cloudy", "partly_cloudy", "star_photos"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASSES)}
INDEX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_IMAGE_DIM = 200
IMG_SIZE = (160, 160)
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

MAX_UPLOAD_MB = 25
