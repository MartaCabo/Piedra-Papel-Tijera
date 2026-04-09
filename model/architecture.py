from tensorflow.keras.models import Model
from tensorflow.keras.layers import ( Conv2D, MaxPooling2D,
    Flatten, Dense, Dropout)
from tensorflow.keras import Input
import tensorflow as tf

def create_data_augmentation():
    data = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),  
        # Volteo horizontal aleatorio por imagen

        tf.keras.layers.RandomRotation(0.05),  
        # Rotación aleatoria hasta ±15% de 360° (~±54°)

        tf.keras.layers.RandomTranslation(0.05, 0.05),
        # Traslación aleatoria hasta ±5% del tamaño de la imagen en ambas direcciones

        #tf.keras.layers.RandomZoom(0.2),  
        # Zoom aleatorio hasta ±20% (acercamiento o alejamiento)

        #tf.keras.layers.RandomBrightness(0.1),  
        # Variación aleatoria del brillo en un rango ±20%

        #tf.keras.layers.RandomContrast(0.2)  
        # Variación aleatoria del contraste en un rango ±20%
    ], name="data_augmentation")

    return data

def create_CNN_backbone( input_tensor, #Tensor de entrada para el bloque convolucional  
    conv_filters=(32, 64), #Número de filtros en cada capa convolucional (2 capas)
    kernel_size=(3, 3), #Tamaño del filtro que recorre la imagen
    dense_units=128, #Número de neuronas de la capa densa antes de la salida
    dropout_rate=0.4, #Tasa de dropout para regularización (40% de neuronas se desactivan aleatoriamente durante el entrenamiento)
    n_classes=3
):
    h = input_tensor

    # Bloques convolucionales
    for filters in conv_filters:
        h = Conv2D(filters=filters, kernel_size=kernel_size,
                   activation="relu", padding="same")(h)
        h = MaxPooling2D(pool_size=(2, 2))(h)

    # Módulo de clasificación
    h = Flatten()(h)
    h = Dense(units=dense_units, activation="relu")(h)

    if dropout_rate is not None:
        h = Dropout(rate=dropout_rate)(h)

    output = Dense(units=n_classes, activation='softmax')(h)

    return output

def create_RockPaperScissors_model( input_shape, n_classes,
    conv_filters=(32, 64),
    kernel_size=(3, 3),
    dense_units=128,
    dropout_rate=0.4,
    use_augmentation=True
):
    # Input
    inputs = Input(shape=input_shape)

    x = inputs

    # --- Data Augmentation ---
    if use_augmentation:
        data_augmentation = create_data_augmentation()
        x = data_augmentation(x)

    # --- CNN Backbone ---
    outputs = create_CNN_backbone(
        input_tensor=x,
        conv_filters=conv_filters,
        kernel_size=kernel_size,
        dense_units=dense_units,
        dropout_rate=dropout_rate,
        n_classes=n_classes)

    # Modelo final
    model = Model(inputs=inputs, outputs=outputs)

    return model