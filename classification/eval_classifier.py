import tensorflow as tf
from utils import veri_yukleyici
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

test_yolu = "data/classification/test"
model = tf.keras.models.load_model("classification/model_son.h5")
test_veri = veri_yukleyici(test_yolu, batch_boyutu=1) # 1 cunku tek tek test etcez
gercek_etiketler = [] # suan lıstelerımızı bos olusturuyroz
tahmin_etiketleri = []

for goruntu, etiket in test_veri:
    tahmin = model.predict(goruntu)
    tahmin_sinifi = np.argmax(tahmin, axis=1)
    
    gercek_etiketler.extend(etiket.numpy())
    tahmin_etiketleri.extend(tahmin_sinifi)

# olabılcek durumlar yaniverileirmizin isimleri sınıfları
sinif_isimleri = ["deburring", "inclusion", "rolled_pit", "silk_spot", "waist_folding"]

print("\n *** siniflandirma Raporu***  \n")
print(classification_report(gercek_etiketler, tahmin_etiketleri, target_names=sinif_isimleri))

#matrix , verileri görselleştirmek için 
cm = confusion_matrix(gercek_etiketler, tahmin_etiketleri)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=sinif_isimleri, yticklabels=sinif_isimleri)
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Confusion Matrix")
plt.show()
