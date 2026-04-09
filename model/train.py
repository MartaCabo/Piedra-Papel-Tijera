from tensorflow.keras.models import load_model

def compile_model(model):
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs=15):
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        verbose=1
    )
    return history

def save_model(model, path="model.h5"):
    model.save(path)


def load_trained_model(path="model.h5"):
    return load_model(path, compile=False)

