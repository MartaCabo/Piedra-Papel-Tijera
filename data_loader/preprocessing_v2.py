from sklearn.model_selection import train_test_split
import numpy as np
import random

def split_data(X, y, test_size=0.1):
    return train_test_split(X, y, test_size=test_size, random_state=42)

def normalize_data(X_train, X_val):
    X_train = X_train.astype("float32") / 255.0
    X_val = X_val.astype("float32") / 255.0
    return X_train, X_val

def preprocesar_imagenes(X, y, size=(128, 128)):
    X_processed = []
    for img in X:
        if img is None: continue
        img = img.resize((size[1], size[0]))
        X_processed.append(np.array(img))
    return np.array(X_processed, dtype=np.float32), np.array(y)

def seleccionar_pngs(X, y, rutas, multiplo=1.0):
    idx_jpg, idx_png = [], []
    for i, ruta in enumerate(rutas):
        if ruta.lower().endswith((".jpg", ".jpeg")):
            idx_jpg.append(i)
        elif ruta.lower().endswith(".png"):
            idx_png.append(i)
    
    num_png_deseados = int(len(idx_jpg) * multiplo)
    idx_png_sel = random.sample(idx_png, min(num_png_deseados, len(idx_png)))
    idx_final = idx_jpg + idx_png_sel
    random.shuffle(idx_final)
    return X[idx_final], y[idx_final]