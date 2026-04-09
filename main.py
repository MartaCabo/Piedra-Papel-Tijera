import argparse
from pathlib import Path
import random
import os 
import numpy as np


from data_loader.loader import load_dataset
from data_loader.preprocessing import split_data, normalize_data, preprocesar_imagenes, seleccionar_pngs
from model.architecture import create_RockPaperScissors_model
from model.train import compile_model, save_model, load_trained_model
from game.logic import play_rock_paper_scissors, show_game_result
from model.plots import plot_history

MODEL_PATH = "model.keras"


# --- Argumentos ---
parser = argparse.ArgumentParser()
parser.add_argument("--train", action="store_true", help="Entrenar modelo nuevo")
args = parser.parse_args()

# Semillas para reproducibilidad
random.seed(42)
np.random.seed(42)
# --- 1. Modelo ---
if args.train or not os.path.exists(MODEL_PATH):
    print("🔄 Entrenando modelo...")

    # Cargar datos
    X, y, rutas = load_dataset("data")
    #Preprocesar datos
    X,y = preprocesar_imagenes(X,y) 
    #Seleccionar subconjunto de datos entrenamiento
    X,y = seleccionar_pngs(X, y, rutas,  multiplo = 2.5) #Ajusta este valor para controlar la cantidad de PNG respecto a JPG

    #Dividir y normalizar datos
    X_train, X_val, y_train, y_val = split_data(X, y)
    X_train, X_val = normalize_data(X_train, X_val)

    # Crear modelo
    model = create_RockPaperScissors_model(
        input_shape=X_train.shape[1:],
        n_classes=3,
        conv_filters=(32,64,128), #Aumentamos la capacidad del modelo
        kernel_size=(3, 3),
        dense_units= 128,
        dropout_rate=0.3, #Reducimos ligeramente el dropout para aprovechar más la capacidad del modelo
        use_augmentation=True
        )
    
    model.summary()
    model = compile_model(model)

    # Entrenar 
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        verbose=1
    )

    # Guardar
    save_model(model, MODEL_PATH)
    print("✅ Modelo guardado")

    #Imprimir resultados de entrenamiento
    plot_history(history)

else:
    print("📦 Cargando modelo existente...")
    # Revisa que el modelo existe
    try: 
        model = load_trained_model(MODEL_PATH)
    except FileNotFoundError:
        print("❌ Modelo no encontrado")
        exit(1)

# --- 2. Test ---
test_path = Path("data") / "test_images"
#Creamos una lista con las imágenes de prueba
test_images = list(test_path.glob("*.jpeg")) #Imágenes propias
test_images += list(test_path.glob("*.png")) #Imágenes del dataset original
#Aplicar el modelo a todas las imágenes de prueba
for image in test_images:
    user_move, computer_move, computer_img, confidence = play_rock_paper_scissors(
                            img_path=image,
                            model=model,
                            response_images_dir= "data/response_images")

    print(f"Usuario: {user_move}")
    print(f"Computadora: {computer_move}, confianza: {confidence:.2f}")

    show_game_result(image, user_move, computer_move, computer_img)