import tensorflow as tf
from model import modeli_olustur
from utils import veri_yukleyici
import os

train_yolu = "data/classification/train"
val_yolu = "data/classification/val"

train_veri = veri_yukleyici(train_yolu)
val_veri = veri_yukleyici(val_yolu)

#modeli olutur
model = modeli_olustur(sinif_sayisi=5)

# Callback ayarlari kayıt etme sekli ve stop kismi
kayit_klasoru = "classification/checkpoints"
os.makedirs(kayit_klasoru, exist_ok=True)

kayit = tf.keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(kayit_klasoru, "en_iyi_model.h5"),
    save_best_only=True,
    monitor="val_accuracy",
    mode="max"
)

erken_durdurma = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    restore_best_weights=True
)

sonuc = model.fit(
    train_veri,
    validation_data=val_veri,
    epochs=20,
    callbacks=[kayit, erken_durdurma]
)
# model dosyasi kaydetme şeklim
model.save("classification/model_son.h5")
print("Eğitim tamamlandii.")
