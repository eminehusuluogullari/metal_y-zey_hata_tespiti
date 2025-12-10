import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

model_yolu = "classification/checkpoints/en_iyi_model.h5"
sinif_isimleri = ["deburring", "inclusion", "rolled_pit", "silk_spot", "waist_folding"]

# boyutu model booyutumuza ayarlayaliim
hedef_boyut = (224, 224)



def gorsel_yukle_ve_hazirla(gorsel_yolu):

    gorsel = tf.keras.utils.load_img(gorsel_yolu, target_size=hedef_boyut)
    gorsel_dizi = tf.keras.utils.img_to_array(gorsel)
    gorsel_dizi = np.expand_dims(gorsel_dizi, axis=0)
    return gorsel, gorsel_dizi


def tahmin_yap(model, girdi_dizi):
    cikti = model.predict(girdi_dizi) # orn 1 4 5 6 9 gıbı 5 durumunda olasıklık degerı gelıyro dızı olarka


    # bır cıktı verıyorlar
    skorlar = cikti[0]
        # olasılıga cevırmek ıcın softmax kullanadık
    olasiliklar = tf.nn.softmax(skorlar).numpy()

    en_iyi_indeks = int(np.argmax(olasiliklar))
    tahmin_sinif = sinif_isimleri[en_iyi_indeks]
    tahmin_olasilik = float(olasiliklar[en_iyi_indeks])

    return tahmin_sinif, tahmin_olasilik, olasiliklar


def ana(gorsel_yolu):
    print(f"görüntü adrei: {gorsel_yolu}")

    print("Model yüklenıyor")
    model = tf.keras.models.load_model(model_yolu)
    print("model yüklendi\n")

    gorsel, girdi_dizi = gorsel_yukle_ve_hazirla(gorsel_yolu)

    tahmin_sinif, tahmin_olasilik, olasiliklar = tahmin_yap(model, girdi_dizi)

    print("SONUÇLAR ************")
    print(f"Tahmin edilen sinif: {tahmin_sinif}")
    print(f"Olasılik: %{tahmin_olasilik * 100:.2f}\n")


    plt.figure(figsize=(10, 4))

    
    plt.subplot(1, 2, 1)
    plt.imshow(gorsel)
    plt.axis("off")
    plt.title("Girdi görüntüsü")

    
    plt.subplot(1, 2, 2)
    indeksler = np.arange(len(sinif_isimleri))
    plt.bar(indeksler, olasiliklar)
    plt.xticks(indeksler, sinif_isimleri, rotation=45)
    plt.ylabel("Olasilikk")
    plt.title("Sınıf Olasiıkları")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    gorsel_yolu = "data/classification/test/deburring/debur_img_005.jpg"
    
    print("seçtiğimiz test görüntüsü:", gorsel_yolu)
    ana(gorsel_yolu)

