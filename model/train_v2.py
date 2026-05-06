from data_loader.loader import load_dataset
from data_loader.preprocessing import preprocesar_imagenes, seleccionar_pngs, split_data, normalize_data
from utils.models import create_RockPaperScissors_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

def train():
    X, y, rutas = load_dataset("../data")
    X, y = preprocesar_imagenes(X, y)
    X, y = seleccionar_pngs(X, y, rutas, multiplo=2)
    X_train, X_val, y_train, y_val = split_data(X, y)
    X_train, X_val = normalize_data(X_train, X_val)

    model = create_RockPaperScissors_model((128, 128, 3), n_classes=3, dropout_rate=0.3)
    model.compile(optimizer=Adam(learning_rate=0.0001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=15, batch_size=32, callbacks=[early_stop])
    
    model.save("model.keras")
    print("Modelo entrenado y guardado.")

if __name__ == "__main__":
    train()