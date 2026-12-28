"""Clean the dataset (remove empty cloud_cover, corrupt/AVIF/tiny files, and
cross-class duplicates) and generate deterministic stratified train/val/test splits.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import CLASSES, DATASET_DIR, MIN_IMAGE_DIM, REPORTS_DIR, ROOT_LABEL_MAP, SPLITS_FILE, CLASS_TO_INDEX
from src.preprocessing import compute_sha256, create_stratified_splits, inspect_image_file


def main() -> None:
    report = {
        "removed_empty_dirs": [],
        "removed_invalid": [],
        "removed_duplicates": [],
        "kept_per_class": {},
    }

    # 1. Remove empty stray directories (like dataset/cloud_cover)
    for item in sorted(DATASET_DIR.iterdir()):
        if item.is_dir() and item.name not in CLASSES:
            files = [p for p in item.rglob("*") if p.is_file()]
            if not files:
                shutil.rmtree(item)
                report["removed_empty_dirs"].append(str(item))
                print(f"Removed empty stray dir: {item}")

    # 2. Validate every file and deduplicate globally by SHA-256
    # Prefer keeping newer Pexels-curated images over legacy filenames if duplicates collide.
    candidates: list[tuple[int, str, Path]] = []
    for cls in CLASSES:
        cls_dir = DATASET_DIR / cls
        if not cls_dir.is_dir():
            continue
        for path in sorted(cls_dir.iterdir()):
            if not path.is_file():
                continue
            priority = 0 if "_pexels_" in path.name else 1
            candidates.append((priority, cls, path))

    candidates.sort(key=lambda t: (t[0], t[1], t[2].name))

    seen_hashes: dict[str, str] = {}
    clean_records: list[dict] = []

    for _, cls, path in candidates:
        ok, reason, size = inspect_image_file(path, min_dim=MIN_IMAGE_DIM)
        if not ok:
            report["removed_invalid"].append({"class": cls, "file": path.name, "reason": reason})
            path.unlink()
            continue

        digest = compute_sha256(path)
        if digest in seen_hashes:
            report["removed_duplicates"].append({
                "class": cls,
                "file": path.name,
                "duplicate_of": seen_hashes[digest],
            })
            path.unlink()
            continue

        seen_hashes[digest] = f"{cls}/{path.name}"
        clean_records.append({
            "filepath": str(path.resolve()),
            "class_name": cls,
            "width": size[0],
            "height": size[1],
            "sha256": digest,
        })

    # 3. Create deterministic stratified 70/15/15 split
    splits_df = create_stratified_splits(clean_records, SPLITS_FILE)

    for cls in CLASSES:
        report["kept_per_class"][cls] = int((splits_df["class_name"] == cls).sum())
    report["total_kept"] = int(len(splits_df))
    report["split_counts"] = splits_df["split"].value_counts().to_dict()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "dataset_cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Keep root label_map.json synced to clean 4-class map
    with open(ROOT_LABEL_MAP, "w", encoding="utf-8") as f:
        json.dump(CLASS_TO_INDEX, f, indent=2)

    print("\n=== Dataset Cleaning Complete ===")
    print(f"Removed empty dirs: {len(report['removed_empty_dirs'])}")
    print(f"Removed invalid/unreadable/tiny files: {len(report['removed_invalid'])}")
    print(f"Removed duplicate files (within/cross-class): {len(report['removed_duplicates'])}")
    print(f"Total clean unique images kept: {report['total_kept']}")
    print("Per class:", report["kept_per_class"])
    print("Splits:", report["split_counts"])
    print(f"Saved splits CSV to: {SPLITS_FILE}")


if __name__ == "__main__":
    main()
