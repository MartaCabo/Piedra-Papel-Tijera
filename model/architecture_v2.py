from tensorflow.keras.models import Model
from tensorflow.keras.layers import ( Conv2D, MaxPooling2D,
    Flatten, Dense, Dropout)
from tensorflow.keras import Input
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import ( Conv2D, MaxPooling2D,Flatten, Dense, Dropout)
from tensorflow.keras import Input
import tensorflow as tf

#----------------------------------------------------------------------#
#----------------------------------------------------------------------#
#----- aqui es donde hacemos el cambio por un modelo preentrenado -----#
#----------------------------------------------------------------------#
#----------------------------------------------------------------------#
def create_data_augmentation():
    data = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),      # Aumentamos rotación
        tf.keras.layers.RandomTranslation(0.05, 0.05)#, # Aumentamos traslación
        #tf.keras.layers.RandomContrast(0.05),       # ¡NUEVO! Cambios de contraste
        #tf.keras.layers.RandomBrightness(0.05),     # ¡NUEVO! Cambios de luz
    ], name="data_augmentation")
    return data

#----------------------------------------------------------------------#
#----------------------------------------------------------------------#
#----- aqui es donde hacemos el cambio por un modelo preentrenado -----#
#----------------------------------------------------------------------#
#----------------------------------------------------------------------#

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D

def create_CNN_backbone(input_tensor, n_classes=3, dropout_rate=0.4):
    # Usamos MobileNetV2 como base, sin la capa final y con pesos de ImageNet
    base_model = MobileNetV2(input_shape=(128, 128, 3),
                             include_top=False,
                             weights='imagenet',
                             input_tensor=input_tensor)
    
    # Congelamos la base para que no se destruya lo que ya sabe
    base_model.trainable = False 

    h = base_model.output
    h = GlobalAveragePooling2D()(h) # Colapsa los mapas espaciales
    h = Dense(128, activation='relu')(h)
    
    if dropout_rate:
        h = Dropout(dropout_rate)(h)
        
    output = Dense(n_classes, activation='softmax')(h)
    return output


#----------------------------------------------------------------------#
#----------------------------------------------------------------------#
#----- aqui es donde hacemos el cambio por un modelo preentrenado -----#
#----------------------------------------------------------------------#
#----------------------------------------------------------------------#
def create_RockPaperScissors_model(input_shape, n_classes, dropout_rate=0.4, use_augmentation=True):
    # 1. Definir la entrada
    inputs = tf.keras.Input(shape=input_shape)
    x = inputs

    # 2. Aplicar Aumento de Datos (si se solicita)
    if use_augmentation:
        data_augmentation = create_data_augmentation()
        x = data_augmentation(x)

    # 3. Llamar al nuevo Backbone (fíjate que ya NO le pasamos conv_filters)
    outputs = create_CNN_backbone(
        input_tensor=x,
        n_classes=n_classes,
        dropout_rate=dropout_rate
    )

    # 4. Crear el modelo final
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    return model