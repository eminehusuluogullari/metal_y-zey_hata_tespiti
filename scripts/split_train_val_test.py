import os
import shutil
import random

# tarin test val olarka bölerız 
def veri_bolme(ham_klasor, cikti_klasor, oran_train=0.7, oran_val=0.15, oran_test=0.15):

    siniflar = os.listdir(ham_klasor)

    for sinif in siniflar:
        sinif_yolu = os.path.join(ham_klasor, sinif)
        gorseller = os.listdir(sinif_yolu)

        random.shuffle(gorseller)

        adet = len(gorseller)
        adet_train = int(adet * oran_train)
        adet_val = int(adet * oran_val)

        train_listesi = gorseller[:adet_train]
        val_listesi = gorseller[adet_train:adet_train + adet_val]
        test_listesi = gorseller[adet_train + adet_val:]

        # kopayalama döngüsü
        for isim, liste in [("train", train_listesi), ("val", val_listesi), ("test", test_listesi)]:
            hedef_klasor = os.path.join(cikti_klasor, isim, sinif)
            os.makedirs(hedef_klasor, exist_ok=True)

            for dosya in liste:
                kaynak = os.path.join(sinif_yolu, dosya)
                hedef = os.path.join(hedef_klasor, dosya)
                shutil.copy(kaynak, hedef)

    print("Veri bolme islemi tamamlandii.")


if __name__ == "__main__":
    ham_gorsel_klasoru = "data/raw/images"
    cikti_klasoru = "data/classification"

    veri_bolme(ham_gorsel_klasoru, cikti_klasoru)
