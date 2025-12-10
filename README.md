
# **Metal Yüzey Hata Sınıflandırma – C5DATA2**

Bu çalışma, C5DATA2 veri setindeki metal yüzey görüntülerini kullanarak beş farklı hata tipini ayırt edebilen bir sınıflandırma modeli geliştirmek amacıyla yapılmıştır. Modelin temelini EfficientNetB0 oluşturuyor ve bazı sınıflarda az veri olması nedeniyle ek sentetik görüntüler üretilmiştir.

*************************************

## **Veri Seti**

Kullanılan veri seti Kaggle’da açık olarak paylaşılıyor:
[https://www.kaggle.com/datasets/niclinn/c5data2/data]

Sınıflar:

* deburring
* inclusion
* rolled_pit
* silk_spot
* waist_folding

Veriler eğitim, doğrulama ve test olacak şekilde ayrı klasörlere bölünmüştür.

****************************************************

## **Model Yapısı**

Model EfficientNetB0 tabanı üzerine kurulmuştur. Üstüne:

* GlobalAveragePooling
* Dropout
* 5’li softmax çıkış katmanı

eklenmiştir.

Optimizer olarak **Adam**, kayıp fonksiyonu olarak **SparseCategoricalCrossentropy** kullanılmıştır.
Eğitim sırasında ModelCheckpoint ve EarlyStopping callback’leri aktif edilmiştir.

********************************************

## **Eğitim Sonuçları (Kısa Özet)**

Doğrulama doğruluğu yaklaşık **%92–93** seviyesindedir.
Bazı sınıflarda sonuçlar şu şekildedir:

 Sınıf          F1-Score 
 
 deburring      1.00     
 inclusion      0.85     
 rolled_pit     0.33     
 silk_spot      0.96     
 waist_folding  0.93     

Özellikle rolled_pit sınıfında az veri olduğu için ek sentetik örnekler üretilmiş ve genel performans iyileşmiştir.

*********************************************************

## **Grad-CAM**

Modelin hangi bölgeye bakarak karar verdiğini anlamak için Grad-CAM uygulanmıştır.
Bu sayede sınıflandırma sırasında görüntünün hangi alanlarının etkili olduğu görselleştirilmiştir.

***************************************************

## **Proje Klasör Yapısı**

```
c5data2-metal-defect/
│── classification/
│   train_classifier.py
│   eval_classifier.py
│   gradcam.py
│   tahmin_tek_gorsel.py
│
│── scripts/
│   split_train_val_test.py
│   generate_synthetic_rolled_pit.py
│
│── data/
│── checkpoints/
│── notebook/
│   demo.ipynb
│
│── requirements.txt
│── README.md
```

**********************************************

## **Kullanım**

### Modeli eğitmek:

```
python classification/train_classifier.py
```

### Test verisi üzerinde sonuç almak:

```
python classification/eval_classifier.py
```

### Tek görüntü için tahmin:

```
python classification/tahmin_tek_gorsel.py GORSEL_YOLU
```

### Grad-CAM çıktısı oluşturmak:

```
python classification/gradcam.py
```

### Sentetik rolled_pit oluşturmak:

```
python scripts/generate_synthetic_rolled_pit.py
```

*********************************************

## **Özet**

Bu projede metal yüzeylerdeki beş temel hata tipi EfficientNet tabanlı bir model ile sınıflandırılmıştır. Az veri içeren sınıflarda veri artırımı uygulanmış, modelin karar verdiği bölgeler Grad-CAM ile incelenmiş ve istenen doğruluk seviyesine ulaşılmıştır.

