from tensorflow.keras.models import load_model

def compile_model(model):
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model



def save_model(model, path="model.h5"):
    model.save(path)


def load_trained_model(path="model.h5"):
    return load_model(path, compile=False)

