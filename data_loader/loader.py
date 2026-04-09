from pathlib import Path
from PIL import Image
import numpy as np

LABELS = {
    "rock": 0,
    "paper": 1,
    "scissors": 2
}

def load_images_from_folder(folder_path):
    images = []
    for img_path in folder_path.iterdir():
        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            img = Image.open(img_path).convert("RGB")
            images.append(img)
    return images


def load_dataset(base_path="data"):
    rock = load_images_from_folder(Path(base_path) / "rock")
    paper = load_images_from_folder(Path(base_path) / "paper")
    scissors = load_images_from_folder(Path(base_path) / "scissors")

    X, y = [], []

    for img in rock:
        X.append(np.array(img))
        y.append(LABELS["rock"])

    for img in paper:
        X.append(np.array(img))
        y.append(LABELS["paper"])

    for img in scissors:
        X.append(np.array(img))
        y.append(LABELS["scissors"])

    return np.array(X), np.array(y)