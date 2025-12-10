import cv2
import os
import numpy as np
from glob import glob

# asıl eksik verıolan sınfıın verılerı 
giris_klasoru = "data/raw/images/rolled_pit" 

# veri artırma yaapcagımız yol
cikis_klasoru = "data/synthetic/rolled_pit"
os.makedirs(cikis_klasoru, exist_ok=True)


# uurdakı degelerı aşırı oynamadan sectım bır makalet boyle kullanılması onerıırlıyor yoksa model  bozulabılırmıs
def gaussian_gurultu(cekirdek):
    gurultu = np.random.normal(0, 15, cekirdek.shape).astype(np.uint8) # 15 döndürme derecesi
    return cv2.add(cekirdek, gurultu)

def parlaklik(cekirdek):
    alpha = 1 + np.random.uniform(-0.3, 0.3) # parlaklık artırıp azaltma kısmı
    beta = np.random.randint(-25, 25)
    return cv2.convertScaleAbs(cekirdek, alpha=alpha, beta=beta)

def bulanıklık(cekirdek):
    return cv2.GaussianBlur(cekirdek, (5, 5), 0)

def dondurme(cekirdek):
    h, w = cekirdek.shape[:2]
    aci = np.random.randint(-15, 15)
    matris = cv2.getRotationMatrix2D((w//2, h//2), aci, 1)
    return cv2.warpAffine(cekirdek, matris, (w, h))

def perspektif(cekirdek):
    h, w = cekirdek.shape[:2]
    pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
    pts2 = np.float32([[np.random.randint(0,20), np.random.randint(0,20)],
                       [w-np.random.randint(0,20), np.random.randint(0,20)],
                       [np.random.randint(0,20), h-np.random.randint(0,20)],
                       [w-np.random.randint(0,20), h-np.random.randint(0,20)]])
    mat = cv2.getPerspectiveTransform(pts1, pts2)
    return cv2.warpPerspective(cekirdek, mat, (w, h))

# görselleri alıyoruz giriş yolu dıye belirtilen orjınal goruntulerın oldugu kısımdan
gorseller = glob(os.path.join(giris_klasoru, "*.jpg"))
sayac = 0 # üretilen yenı goruntulerı ısımlendıırken kullnacagız forataşrı aynı skeılde kaydedbılmek içim

for yol in gorseller:
    orijinal = cv2.imread(yol)

    # yenı uretılendlerı de ısmıne uygun formtta kaydedıyoruz boyle sıımelrle kaydedıyrouz cunku denme yaparken ısmınden tahmeın soncunu karıslastırmak kolay olacak 
    # aslını kaydedıyoruz
    cv2.imwrite(os.path.join(cikis_klasoru, f"orijinal_{sayac}.jpg"), orijinal)
    cv2.imwrite(os.path.join(cikis_klasoru, f"noise_{sayac}.jpg"),
                gaussian_gurultu(orijinal))
    cv2.imwrite(os.path.join(cikis_klasoru, f"blur_{sayac}.jpg"),
                bulanıklık(orijinal))
    cv2.imwrite(os.path.join(cikis_klasoru, f"bright_{sayac}.jpg"),
                parlaklik(orijinal))
    cv2.imwrite(os.path.join(cikis_klasoru, f"rotate_{sayac}.jpg"),
                dondurme(orijinal))
    cv2.imwrite(os.path.join(cikis_klasoru, f"warp_{sayac}.jpg"),
                perspektif(orijinal))
    sayac += 1

print("sentteik  veri oluşturma tamamlandii.")
