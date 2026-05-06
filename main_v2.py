import argparse
from pathlib import Path
import random
import os 
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam


from data_loader.loader import load_dataset
from data_loader.preprocessing import (
    preprocesar_imagenes, 
    seleccionar_pngs, 
    split_data, 
    normalize_data
)
from utils.models import create_RockPaperScissors_model


MODEL_PATH = "model.keras"

# --- Funciones de utilidad que faltaban ---
def compile_model(model, learning_rate=0.0001):
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def save_model(model, path):
    model.save(path)

def load_trained_model(path):
    return tf.keras.models.load_model(path)

def plot_history(history):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Precisión')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Pérdida')
    plt.legend()
    plt.show()

# --- Lógica Principal ---

def main():
    # --- Argumentos ---
    parser = argparse.ArgumentParser(description="Entrenar o ejecutar el juego de Piedra, Papel o Tijera")
    parser.add_argument("--train", action="store_true", help="Entrenar modelo nuevo")
    args = parser.parse_args()

    # Semillas para reproducibilidad
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    #--- 1. Entrenamiento / Carga ---#
    if args.train or not os.path.exists(MODEL_PATH):
        print("🔄 Modo: Entrenando modelo...")

        # Cargar datos (Ajusta la ruta según tu estructura local)
        ruta_externa = Path("./data") 
        if not ruta_externa.exists():
            print(f"❌ Error: No se encuentra la carpeta de datos en {ruta_externa}")
            return

        X, y, rutas = load_dataset(ruta_externa)
        X, y = preprocesar_imagenes(X, y) 
        
        # Control de cantidad de PNG respecto a JPG (Multiplo 2)
        X, y = seleccionar_pngs(X, y, rutas, multiplo=2) 

        # Dividir y normalizar datos
        X_train, X_val, y_train, y_val = split_data(X, y)
        X_train, X_val = normalize_data(X_train, X_val)

        # Crear modelo
        model = create_RockPaperScissors_model(
            input_shape=(128, 128, 3),
            n_classes=3,
            dropout_rate=0.3, # Control de neuronas desactivadas
            use_augmentation=True
        )
        
        model.summary()
        model = compile_model(model)

        early_stop = EarlyStopping(
            monitor='val_loss', 
            patience=5,
            restore_best_weights=True
        )
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=15,
            batch_size=32,
            callbacks=[early_stop],
            verbose=1
        )

        save_model(model, MODEL_PATH)
        print("✅ Modelo guardado con éxito")
        plot_history(history)

    else:
        print("📦 Modo: Cargando modelo existente...")
        try: 
            model = load_trained_model(MODEL_PATH)
        except Exception as e:
            print(f"❌ Error al cargar el modelo: {e}")
            return

    # --- 2. Test / Juego ---
    # Importamos la lógica del juego (debe estar en utils/game_logic.py)
    try:
        from utils.game_logic import play_rock_paper_scissors, show_game_result
        
        test_path = Path("data") / "test_images"
        test_images = list(test_path.glob("*.jpeg")) + list(test_path.glob("*.png"))
        
        if not test_images:
            print("⚠️ No hay imágenes en data/test_images para probar.")
            return

        image = random.choice(test_images)

        user_move, computer_move, computer_img, confidence = play_rock_paper_scissors(
            img_path=image,
            model=model,
            response_images_dir="data/response_images")

        print(f"\n--- RESULTADO DEL JUEGO ---")
        print(f"Usuario: {user_move}")
        print(f"Computadora: {computer_move} (Confianza: {confidence:.2f})")

        show_game_result(image, user_move, computer_move, computer_img)
    except ImportError:
        print("⚠️ Funciones de juego no importadas. Solo se completó el entrenamiento.")

if __name__ == "__main__":
    main()