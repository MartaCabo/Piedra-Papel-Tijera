from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
import random


def split_data(X, y, test_size=0.1):
    return train_test_split(X, y, test_size=test_size, random_state=42)


def normalize_data(X_train, X_val):
    X_train = X_train.astype("float32") / 255.0
    X_val   = X_val.astype("float32") / 255.0
    return X_train, X_val

import numpy as np

def preprocesar_imagenes(X, y, size=(128, 128)):
    """
    Preprocesa imágenes asegurando tamaño uniforme y formato RGB.
    """

    X_processed = []

    for img in X:
        if img is None:
            continue

        # 1. Redimensionar (PIL usa (width, height))
        img = img.resize((size[1], size[0]))

        # 2. Convertir a numpy array
        img_array = np.array(img)

        X_processed.append(img_array)

    X_processed = np.array(X_processed, dtype=np.float32)
    y = np.array(y)

    return X_processed, y

def seleccionar_pngs(X, y, rutas, multiplo=1.0):
    """
    Selecciona todas las imágenes JPG/JPEG y una cantidad controlada de PNG
    en función de un múltiplo.

    Parámetros:
    ----------
    X : np.array
        Array de imágenes.
    y : np.array
        Array de etiquetas.
    rutas : list
        Lista de rutas de archivo de cada imagen (para identificar si es PNG o JPG).
    multiplo : float
        Proporción de PNG respecto a JPG.
        Ejemplo: si hay 60 JPG y multiplo=3 → se seleccionan 180 PNG.

    Retorna:
    -------
    X_final : np.array
        Imágenes seleccionadas.
    y_final : np.array
        Etiquetas correspondientes.
    """

    # 1. Separar índices de imágenes JPG y PNG
    idx_jpg = []
    idx_png = []

    for i, ruta in enumerate(rutas):
        ruta_lower = ruta.lower()
        if ruta_lower.endswith(".jpg") or ruta_lower.endswith(".jpeg"):
            idx_jpg.append(i)
        elif ruta_lower.endswith(".png"):
            idx_png.append(i)

    # 2. Calcular cuántos PNG queremos seleccionar
    num_jpg = len(idx_jpg)
    num_png_deseados = int(num_jpg * multiplo)

    # 3. Si hay menos PNG de los deseados, usamos todos
    if num_png_deseados > len(idx_png):
        idx_png_seleccionados = idx_png
    else:
        # Selección aleatoria sin reemplazo
        idx_png_seleccionados = random.sample(idx_png, num_png_deseados)

    # 4. Combinar índices finales
    idx_final = idx_jpg + idx_png_seleccionados

    # 5. Mezclar (shuffle) para evitar orden por tipo de imagen
    random.shuffle(idx_final)

    # 6. Seleccionar datos finales
    X_final = X[idx_final]
    y_final = y[idx_final]

    return X_final, y_final