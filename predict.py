# predict.py
import cv2
import joblib
import json
import numpy as np


# load model
model = joblib.load("light_pollution_model.pkl")

# load label map
with open("label_map.json", "r") as f:
    label_map = json.load(f)

# invert dictionary to map label → folder name
label_map = {int(k): v for k, v in label_map.items()}

def predict_image(path):
    img = cv2.imread(path)
    if img is None:
        print("Could not read image:", path)
        return
    
    img = cv2.resize(img, (64, 64))
    img = img.flatten().astype(np.float32) / 255.0

    pred = model.predict([img])[0]
    label_name = label_map[pred]

    print("\nPrediction:")
    print(f"Label: {pred}")
    print(f"Category: {label_name}")

# change filename here to test your image
test_image = "dataset/cloudy/clody10.jpg"  # ← replace with your file inside project folder

predict_image(test_image)
