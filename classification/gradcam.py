import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt


model_yolu = "classification/checkpoints/en_iyi_model.h5"
sinif_isimleri = ["deburring", "inclusion", "rolled_pit", "silk_spot", "waist_folding"]


hedef_boyut = (224, 224)


def gorsel_hazirla(yol):
    gorsel = tf.keras.utils.load_img(yol, target_size=hedef_boyut)
    gorsel_array = tf.keras.utils.img_to_array(gorsel)
    gorsel_array = np.expand_dims(gorsel_array, axis=0)
    return gorsel, gorsel_array


def gradcam_olustur(model, girdi, sinif_indeksi):

    son_konv_katman = None # son con katmanını bulmak ıcın
    for layer in model.layers[::-1]:
        if len(layer.output_shape) == 4:
            son_konv_katman = layer.name
            break

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(son_konv_katman).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(girdi)
        kayip = predictions[:, sinif_indeksi]


    gradyanlar = tape.gradient(kayip, conv_output)[0]

    conv_output = conv_output[0].numpy()
    gradyanlar = gradyanlar.numpy()

    # her kanalın agrılıgı
    agirliklar = np.mean(gradyanlar, axis=(0, 1))


    heatmap = np.zeros(conv_output.shape[:2], dtype=np.float32)

    for i, agirlik in enumerate(agirliklar):
        heatmap += agirlik * conv_output[:, :, i]

# negatıfler normalize edilıyor
    heatmap = np.maximum(heatmap, 0)
    heatmap /= heatmap.max() + 1e-8

    return heatmap



def gradcam_goster(ham_gorsel, heatmap, alfa=0.5):
    heatmap = cv2.resize(heatmap, (ham_gorsel.width, ham_gorsel.height))
    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)


    birlesik = heatmap_color * alfa + np.array(ham_gorsel) * (1 - alfa)
    birlesik = np.uint8(birlesik)

    return heatmap_color, birlesik


def ana(gorsel_yolu):


    model = tf.keras.models.load_model(model_yolu)
    ham_gorsel, girdi = gorsel_hazirla(gorsel_yolu)

    tahmin = model.predict(girdi)[0]
    sinif_indeksi = np.argmax(tahmin)
    sinif_adi = sinif_isimleri[sinif_indeksi]

    heatmap = gradcam_olustur(model, girdi, sinif_indeksi)
    heatmap_img, birlesik_img = gradcam_goster(ham_gorsel, heatmap)

    print(f"Tahmin edilen grup, sınif {sinif_adi}")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(ham_gorsel)
    plt.title("Orijinal Görsel")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap_img)
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")



    plt.subplot(1, 3, 3)
    plt.imshow(birlesik_img)
    plt.title("Heatmap + Görsel")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    gorsel_yolu = "data/classification/test/deburring/debur_img_005.jpg"
    ana(gorsel_yolu)




