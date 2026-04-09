from pathlib import Path
from PIL import Image
import numpy as np

LABELS = {
    "rock": 0,
    "paper": 1,
    "scissors": 2
}

def load_images_from_folder(folder_path):
    data = []
    for img_path in folder_path.iterdir():
        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            img = Image.open(img_path).convert("RGB")
            data.append((img, str(img_path)))  # Guardamos la ruta para identificar el formato después
    return data

def load_dataset(base_path="data"):
    rock = load_images_from_folder(Path(base_path) / "rock")
    paper = load_images_from_folder(Path(base_path) / "paper")
    scissors = load_images_from_folder(Path(base_path) / "scissors")
    
    X, y, rutas = [], [], []

    for img, ruta in rock:
        X.append(img)
        y.append(LABELS["rock"])
        rutas.append(ruta)

    for img, ruta in paper:
        X.append(img)
        y.append(LABELS["paper"])
        rutas.append(ruta)

    for img, ruta in scissors:
        X.append(img)
        y.append(LABELS["scissors"])
        rutas.append(ruta)

    return X, np.array(y), rutas
