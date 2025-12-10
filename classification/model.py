import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

def modeli_olustur(sinif_sayisi=5):
    
    taban_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

    # donduruyorz
    for katman in taban_model.layers:
        katman.trainable = False

    x = taban_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)

    cikti = Dense(sinif_sayisi, activation="softmax")(x)

    model = Model(inputs=taban_model.input, outputs=cikti)

    model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


    return model
