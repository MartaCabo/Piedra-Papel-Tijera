import numpy as np
import random
from PIL import Image
from pathlib import Path
from matplotlib import pyplot as plt

from data_loader.preprocessing import preprocesar_imagenes

LABELS = ["rock", "paper", "scissors"]

def decide_user_move(pred_probs, labels, threshold=0.10):
    sorted_idx = np.argsort(pred_probs)[::-1]
    top1, top2 = sorted_idx[:2]

    diff = pred_probs[top1] - pred_probs[top2]

    if diff < threshold:
        chosen = random.choice([top1, top2])
    else:
        chosen = top1

    return labels[chosen], pred_probs[chosen]

def play_rock_paper_scissors(img_path, model, response_images_dir):
    # 1. Cargar imagen (igual que en dataset)
    img = Image.open(img_path).convert("RGB")

    # 2. Usar la MISMA función de preprocesado
    X, _ = preprocesar_imagenes([img], [0], size=model.input_shape[1:3])

    # 3. Normalizar (igual que en entrenamiento)
    X = X / 255.0

    # 4. Predicción
    pred = model.predict(X)

    user_move, confidence = decide_user_move(
        pred_probs=pred[0],
        labels=LABELS,
        threshold=0.10
    )

    computer_move = {
        "rock": "paper",
        "paper": "scissors",
        "scissors": "rock"
    }[user_move]

    # 5. Imagen de respuesta
    response_images_dir = Path(response_images_dir)
    computer_image_path = response_images_dir / f"{computer_move}.png"
    computer_image = Image.open(computer_image_path).convert("RGB")

    return user_move, computer_move, computer_image, confidence

def show_game_result(user_img_path, user_move, computer_move, computer_img):
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(Image.open(user_img_path))
    plt.title(f"Usuario: {user_move}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(computer_img)
    plt.title(f"Computadora: {computer_move}")
    plt.axis("off")

    plt.show()