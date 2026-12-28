# train_model.py
import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib
import json
import sys

DATA_DIR = "dataset"

# label to folder mapping (including partly_cloudy)
CLASSES = {
    1: "star_photos",
    2: "cloud_cover/clear",
    3: "cloud_cover/partly_cloudy",
    4: "cloud_cover/cloudy"
}

def load_images():
    X = []
    y = []
    counts = {}

    for label, folder in CLASSES.items():
        folder_path = os.path.join(DATA_DIR, folder)
        counts[label] = 0

        if not os.path.isdir(folder_path):
            print(f"ERROR: Missing folder: {folder_path}")
            continue

        print("Loading:", folder_path)
        for file in os.listdir(folder_path):
            if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            if img is None:
                print("  Warning: failed to read", img_path)
                continue

            img = cv2.resize(img, (64, 64))
            img = img.flatten().astype(np.float32) / 255.0  # normalize
            X.append(img)
            y.append(label)
            counts[label] += 1

    return np.array(X), np.array(y), counts

print("Loading images...")
X, y, counts = load_images()

print("\nImage counts per class (label:count -> folder):")
for label, folder in CLASSES.items():
    print(f"  {label}: {counts.get(label,0)} -> {folder}")

total = len(X)
if total == 0:
    print("\nNo images found. Please make sure these folders exist and contain images:")
    for folder in CLASSES.values():
        print("  -", os.path.join(DATA_DIR, folder))
    sys.exit(1)

# Check any class with zero images
zeros = [label for label, c in counts.items() if c == 0]
if zeros:
    print("\nWARNING: The following class labels have 0 images:", zeros)
    print("Either add images to those folders or remove them from CLASSES before training.")
    # we will still continue, but model training will likely fail if a class has zero
    # safer to exit so user can fix
    sys.exit(1)

print(f"\nLoaded total {total} images.")

# split data (use stratify to keep class balance)
if len(set(y)) > 1:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

# simple model (KNN)
model = KNeighborsClassifier(n_neighbors=3)

print("\nTraining model...")
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"Model accuracy: {acc:.4f}")

# save the model
joblib.dump(model, "light_pollution_model.pkl")
print("Model saved: light_pollution_model.pkl")

# save label mapping for use at prediction time
label_map = {str(k): v for k, v in CLASSES.items()}
with open("label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)
print("Label mapping saved: label_map.json")

print("\nDone. Next: create predict.py to load model and make predictions on new images.")
