import tensorflow as tf

def veri_yukleyici(klasor_yolu, hedef_boyut=(224, 224), batch_boyutu=16):
    veri = tf.keras.preprocessing.image_dataset_from_directory(
        klasor_yolu,
        image_size=hedef_boyut,

        batch_size=batch_boyutu,
        shuffle=True
    )

# cpu /gpu kullanımını hızlandırır
    veri = veri.prefetch(buffer_size=tf.data.AUTOTUNE)
    return veri
