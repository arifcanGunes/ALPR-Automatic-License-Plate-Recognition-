"""
augment.py - Plaka Tespit Sistemi V3

Hafif baslangic seti (V3 bolum 8). YALNIZ train'e uygulanir;
validation/test sabit kalir.

  Yatay aynalama    p=0.5  goruntu ve kutular birlikte
  Geometrik         p=0.5  960 SABIT TUVALDE tek bilesik affine
                           olcek [0.5, 1.8], kaydirma en fazla +-%5 tuval
                           ROLL (duzlem ici donme) +-25, KESME (shear) +-8 derece
                           PERSPEKTIF: yaw +-30, pitch +-15 derece
  Renk              p=0.5  parlaklik, kontrast, doygunluk [0.6, 1.4]
                           hue degisimi YOK
  Mosaic, MixUp, agir blur, agresif 0.5 olcek: ilk surumde YOK

V3.1 - donme ve PERSPEKTIF neden eklendi:
  V3'te donme ve shear YOKTU. Sonuc: model egik plakalarda cokuyor.
  Olculen: cepheden test kumesinde recall 0.985, elle cekilmis 5 egik
  fotografta 1/5. Tesla ornegi (egim 22.6 derece, eksene hizali kutu
  orani 1.35) hicbir olcekte (tuvalde 130-408 px) ve +-30 derece hicbir
  egimde bulunamadi; en iyi skor 0.0857, yani gurultu bandinda.

  Etiketler eksene hizali oldugu icin egik bir plakanin kutusu dusuk
  orana sahiptir. V3 verisinin oran dagilimi 4.70 etrafinda dardi, kutu
  bias'i da (logit 0.1799 / logit 0.0378) 4.76'ya ayarliydi. Model 1.35
  oranli bir kutuyu hic gormemisti.

  Iki ayri bozulma var ve ikisi de gerekli:
    roll  (duzlem ICI donme)  - kafayi yana egmek gibi; afin uretir
    yaw   (duzlem DISI donme) - araci yandan gormek; YAMUK uretir

  Afin donusum paralelligi korur, yani kesme (shear) yalnizca
  paralelkenar verir. Araci yandan fotograflayinca plakanin uzak ucu
  yakin ucundan KISA gorunur - bunu ancak projektif donusum (homografi)
  uretir. Olculen: yaw 30 derecede dikdortgenin sol ve sag kenarlari
  arasinda %16 uzunluk farki; afinde fark tam sifir.

  Kutular DORT KOSEDEN yeniden hesaplanir: donmus/yamuklasmis dortgenin
  eksene hizali sinir kutusu alinir. Oran dagilimi boylece genisler -
  istenen tam olarak budur. Olculen: roll 25 derecede oran 4.76 -> 1.62;
  artirilmis kutularin %26'si 2.5'in altinda (V3'te %0 idi).

  Kutu bias'i BILEREK degistirilmedi: deneyde tek degisken artirma
  olsun diye. dataset.train_box_bias artirma oncesi etiketlerden
  hesapliyor, yani 4.76'da kaliyor. Bu yalnizca bir baslangic noktasi.

V3.2 - olcek ve kontrast araliklari neden genisletildi:

  OLCEK  (0.9, 1.1) -> (0.5, 1.8)
  V3.1'de +-%10'du, yani model plakayi hep ayni buyuklukte gordu.
  Olculen bosluk: egitimde <100 px plaka orani %14.4, val ve test'te %20.4.
  Ayrica platesmania'da kamyon plakalari 1920 px fotografta tuvalde 30-45
  px'e dusuyor ve val'de o bandin recall'u 0.400. Ters uctan: plakanin tum
  kareyi kapladigi yakin cekimler de araligin disindaydi (55GN398).

  KONTRAST  (0.8, 1.2) -> (0.6, 1.4)
  07LBT31: gumus minibuste beyaz plaka, kontrast neredeyse sifir, skor 0.02.
  Ayni modelde kirmizi kabin uzerindeki beyaz yazi 0.38 aliyor. Model
  plakanin cevresinden ayristigini varsayiyor olabilir; dar kontrast
  araligi bu varsayimi kirmiyor.

V3.3 - dagilim duzeltmeleri (olculdu, gercek train kutulariyla simulasyon):

  ACI DAGILIMI  uniform -> kirpilmis normal (aci_dagilimi="normal")
  sigma: roll 6, yaw 10, kesme 2, pitch 6 derece. Secim olcume dayali:
  egitimde gorulen karisim dagilimi (affine_p=0.5) val'e yakin olmali.
  Kutu orani p5/p25/p50 -- val 2.10/3.44/4.30; roll sigma 8: 2.06/2.92/
  3.88 (orta fazla egik); roll sigma 5: 2.28/3.18/4.05. 4.7:1 plaka 8
  derece donunce bile kutu orani 2.9'a dusuyor; gercek plakalarin cogu
  +-2-3 derece icinde. Asiri egik vakalar (Tesla, 22-30 derece) icin
  yedek.py (dondurme TTA) var; kuyruk kirpma siniri yine +-25.
  V3.2'de roll/yaw/pitch/kesme TEKDUZE orneklendi. Sonuc: artirilmis
  kutularin en-boy orani medyani 2.25, val'de 4.30; artirilmis kutularin
  yarisi val'in en egik %5'inden daha egikti. Kutu basi zamaninin cogunu
  gercekte nadir gorulen egik plakalara harciyordu ve duz plakalarda da
  kutuyu buyutmeyi ogrenebiliyordu (AP@0.5:0.95 dususu, "bol kutu").
  Simdi aci ~ N(0, sigma), eski sinirlara kirpilmis: kuyruk (Tesla gibi
  30 derece) hala uretilir ama dagilim gercege yakin.

  KUTU YONTEMI  "kose" -> "uyarli"
  Dort kose donusumu DUZ bir plakada kesin dogru. Ama plaka zaten egikse
  eksene hizali kutunun BOS kooseleri de donusur ve yeni kutu gercek
  plakadan buyuk cikar. Oran ar_duz'dan kucuk (zaten egik) kutularda kose
  kutusu ile ic elipsin donusturulmus kutusu karistirilir (elips_agirligi
  0.5; olculen ortalama IoU 0.679 -> 0.725). Duz kutular (oran >= ar_duz)
  icin degisiklik yok.

  OLCEK SINIRI  max_plaka_px
  (0.5, 1.8) ile artirilmis plakalarin %20'si 250 px'ten, %5.7'si teorik
  RF'den (349 px) genisti; val'de 250 px ustu %6, en genis 352 px. Simdi
  olcegin ust siniri, en genis plaka max_plaka_px'i gecmeyecek sekilde
  goruntu basina daraltilir. Donme/yaw sonrasi kutu yine de genisleyebilir;
  donusum sonrasi en genis kutu max(max_plaka_px, orijinal en genis)'i
  asarsa donusum REDDEDILIR (red_genislik).

  ORTUSME (aliasing)  s < 1 iken once Gauss bulaniklik
  Image.transform kucultmeden once suzgec uygulamaz; kucultulen plakalar
  tirtikli kenarli olur. Gercek kucuk plakalar letterbox'tan LANCZOS ile
  gecer. sigma = (1/s - 1)/2 piksel (yaygin anti-alias kurali).

  ATAMA UYUMU  ayarla_atama(mode, radius)
  Cakisma reddi Dataset'in atama kuraliyla (single/center) yapilir;
  Dataset bunu kurulurken cagirir.

Neden sabit tuvalde: goruntuyu butunuyle yeniden boyutlandirip sonra
letterbox yapmak olcek degisimini geri alabilir (V2'de duzeltilen nokta).
Bu yuzden artirma letterbox'tan SONRA, hedef atamasindan ONCE calisir.

Etiket guvenligi (V3 bolum 8, ikinci kisim):
  - Donusumler kutulara VE goruntu gecerlilik maskesine birlikte uygulanir
  - Donusumle acilan bos alanlar ayni dolgu rengiyle (114) doldurulur
  - Kismen kesilen kutu veya YENI grid cakismasi ureten geometrik donusum
    REDDEDILIR; en fazla 5 kez yeniden ornekenir, basarisizsa geometrik
    artirma uygulanmaz
  - Tamamen tuval disinda kalan kutular kaldirilir; gercekten nesnesiz
    kalan goruntu gecerli bir negatif ornektir
  - Gorunur nesnenin etiketi YALNIZ kuculdugu icin silinmez
  - Renk islemi dolgu rengini degistirmemeli; gecersiz bolge yeniden 114
    ile doldurulur

Rastgelelik Python'un `random` modulunden gelir: PyTorch DataLoader her
worker'i ayri seed'ler. numpy.random KULLANMA, DataLoader onu seedlemiyor.

Kullanim:
    import augment, dataset as DS
    aug = augment.Augment()
    ds = DS.PlateDataset(root, "train", augment=aug)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import letterbox as LB

__all__ = ["Augment", "Sayaclar", "draw"]


@dataclass
class Sayaclar:
    """V3: cakisma, kirpilma ve yeniden deneme sayilari kaydedilir.

    UYARI: num_workers > 0 iken her worker Augment'in bir kopyasini alir ve
    bu sayaclar ana surece DONMEZ. Rapor icin num_workers=0 ile bir gecis yap.
    """
    cagri: int = 0
    flip: int = 0
    affine: int = 0
    renk: int = 0
    red_kirpilma: int = 0        # kismen kesilen kutu uretti
    red_cakisma: int = 0         # yeni grid cakismasi uretti
    red_genislik: int = 0        # en genis plaka max_plaka_px'i asti
    affine_vazgecildi: int = 0   # 5 denemede de basarisiz
    kutu_silindi: int = 0        # tamamen tuval disina cikti
    yeniden_deneme: int = 0

    def rapor(self) -> str:
        c = max(1, self.cagri)
        return (f"cagri {self.cagri} | flip {self.flip} ({100*self.flip/c:.0f}%) "
                f"| affine {self.affine} ({100*self.affine/c:.0f}%) "
                f"| renk {self.renk} ({100*self.renk/c:.0f}%)\n"
                f"red: kirpilma {self.red_kirpilma}, cakisma {self.red_cakisma}, "
                f"genislik {self.red_genislik} "
                f"| yeniden deneme {self.yeniden_deneme} "
                f"| affine vazgecildi {self.affine_vazgecildi} "
                f"| silinen kutu {self.kutu_silindi}")


class Augment:
    """letterbox'lanmis 960 tuval uzerinde calisir.

    Imza (dataset.py'nin bekledigi):
        (img_pil_960, boxes_canvas, valid_px) -> (img, boxes, valid_px)

    boxes_canvas : (N,4) [xc,yc,w,h], TUVALE gore normalize
    valid_px     : (960,960) bool, gercek goruntu bolgesi
    """

    def __init__(self,
                 flip_p: float = 0.5,
                 affine_p: float = 0.5,
                 scale: tuple[float, float] = (0.5, 1.8),
                 shift: float = 0.05,
                 rotate: float = 25.0,
                 shear: float = 8.0,
                 yaw: float = 30.0,
                 pitch: float = 15.0,
                 perspektif_d: float | None = None,
                 aci_dagilimi: str = "normal",
                 sigma_roll: float = 6.0,
                 sigma_shear: float = 2.0,
                 sigma_yaw: float = 10.0,
                 sigma_pitch: float = 6.0,
                 kutu_yontemi: str = "uyarli",
                 ar_duz: float = 3.0,
                 elips_agirligi: float = 0.5,
                 max_plaka_px: float | None = 320.0,
                 antialias: bool = True,
                 color_p: float = 0.5,
                 color_range: tuple[float, float] = (0.6, 1.4),
                 max_retries: int = 5,
                 canvas: int = LB.CANVAS,
                 stride: int = LB.STRIDE,
                 pad_value: int = LB.PAD_VALUE,
                 resample=Image.BILINEAR):
        self.flip_p = flip_p
        self.affine_p = affine_p
        self.scale = scale
        self.shift = shift
        self.rotate = rotate
        self.shear = shear
        self.yaw = yaw
        self.pitch = pitch
        # sanal kamera uzakligi (piksel). d = canvas -> |kx*x| <= 0.5*sin(yaw),
        # payda guvenli aralikta kalir. Kucultmek perspektifi sertlestirir.
        self.perspektif_d = float(perspektif_d) if perspektif_d else float(canvas)
        if aci_dagilimi not in ("normal", "uniform"):
            raise ValueError(f"aci_dagilimi: {aci_dagilimi!r}")
        if kutu_yontemi not in ("kose", "uyarli"):
            raise ValueError(f"kutu_yontemi: {kutu_yontemi!r}")
        self.aci_dagilimi = aci_dagilimi
        self.sigma = {"roll": sigma_roll, "shear": sigma_shear,
                      "yaw": sigma_yaw, "pitch": sigma_pitch}
        self.kutu_yontemi = kutu_yontemi
        self.ar_duz = float(ar_duz)
        self.elips_agirligi = float(elips_agirligi)
        self.max_plaka_px = max_plaka_px
        self.antialias = antialias
        self.atama = ("single", 0.5, None)  # Dataset ayarla_atama ile gunceller
        self.color_p = color_p
        self.color_range = color_range
        self.max_retries = max_retries
        self.canvas = canvas
        self.stride = stride
        self.grid = canvas // stride
        self.pad_value = pad_value
        self.resample = resample
        self.sayac = Sayaclar()

    # ------------------------------------------------------------- parcalar

    def ayarla_atama(self, mode: str, radius: float, max_radius_cells=None):
        """Dataset'in hucre atama kurali; cakisma reddi bununla yapilir."""
        if mode not in LB.ASSIGN_MODES:
            raise ValueError(f"mode: {mode!r}")
        self.atama = (mode, float(radius), max_radius_cells)

    def _aci(self, ad: str, sinir: float) -> float:
        """Aci ornekle. normal: N(0, sigma) [-sinir, sinir]'e kirpilmis."""
        if sinir <= 0:
            return 0.0
        if self.aci_dagilimi == "uniform":
            return random.uniform(-sinir, sinir)
        return max(-sinir, min(sinir, random.gauss(0.0, self.sigma[ad])))

    def _olcek_ust(self, boxes) -> float:
        """Goruntu basina olcek ust siniri: en genis plaka max_plaka_px'i
        gecmesin. Alt sinirin altina inmez (o zaman olcek sabit alt sinir)."""
        lo, hi = self.scale
        if self.max_plaka_px is None or not len(boxes):
            return hi
        wmax = float(np.max(boxes[:, 2])) * self.canvas
        if wmax <= 0:
            return hi
        return max(lo, min(hi, self.max_plaka_px / wmax))

    def _flip(self, img, boxes, valid):
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        valid = np.ascontiguousarray(valid[:, ::-1])
        if len(boxes):
            boxes = boxes.copy()
            boxes[:, 0] = 1.0 - boxes[:, 0]       # yalniz merkez aynalanir
        return img, boxes, valid

    def _matris(self, s: float, roll_deg: float, kesme_deg: float) -> np.ndarray:
        """Duzlem ICI 2x2 donusum: olcek, donme (roll), kesme (shear).

            A = s * R(roll) @ Sh(kesme)

        Bu kismin tek basina YETMEDIGI yer: afin donusum paralelligi
        korur, yani dikdortgeni paralelkenara cevirir. Araci yandan
        fotograflayinca plaka YAMUK gorunur - uzak uc yakin uctan kisadir.
        Onu ancak projektif donusum uretir; _homografi'ye bak.
        """
        th = math.radians(roll_deg)
        sh = math.radians(kesme_deg)
        R = np.array([[math.cos(th), -math.sin(th)],
                      [math.sin(th),  math.cos(th)]], dtype=np.float64)
        Sh = np.array([[1.0, math.tan(sh)],
                       [0.0, 1.0]], dtype=np.float64)
        return s * (R @ Sh)

    def _homografi(self, s, roll_deg, kesme_deg, yaw_deg, pitch_deg,
                   tx=0.0, ty=0.0) -> np.ndarray:
        """3x3 ileri homografi: duzlem DISI donme + duzlem ici donusum.

        Fiziksel model: goruntu, kameradan `perspektif_d` piksel uzaktaki
        bir duzlem. Duzlemi dikey eksen etrafinda yaw, yatay eksen
        etrafinda pitch kadar dondur, sonra delik-kamera ile yansit:

            x' = x cos(yaw)   / (1 - kx*x - kp*y)
            y' = y cos(pitch) / (1 - kx*x - kp*y)
            kx = sin(yaw)/d,   kp = sin(pitch)/d

        Paydanin KONUMA baglimligi yamugu uretir: aracin uzak tarafi
        kucuk, yakin tarafi buyuk cikar. Afin donusumde boyle bir payda
        yok - bu yuzden yaw'i afinle (kesmeyle) taklit etmek mumkun
        degildir, kesme yalnizca paralelkenar uretir.

        Sira: merkeze tasi -> perspektif -> afin (roll/olcek/kesme) ->
        merkeze geri + kaydirma.

        Payda guvenligi: |x| <= canvas/2 ve d = canvas oldugundan
        |kx*x| <= 0.5*sin(yaw) <= 0.5; payda sifira gitmez.
        """
        c = self.canvas / 2.0
        d = float(self.perspektif_d)

        T1 = np.array([[1.0, 0.0, -c],
                       [0.0, 1.0, -c],
                       [0.0, 0.0, 1.0]])

        ya, pi = math.radians(yaw_deg), math.radians(pitch_deg)
        P = np.array([[math.cos(ya), 0.0, 0.0],
                      [0.0, math.cos(pi), 0.0],
                      [-math.sin(ya) / d, -math.sin(pi) / d, 1.0]])

        A = np.eye(3)
        A[:2, :2] = self._matris(s, roll_deg, kesme_deg)

        T2 = np.array([[1.0, 0.0, c + tx],
                       [0.0, 1.0, c + ty],
                       [0.0, 0.0, 1.0]])

        return T2 @ A @ P @ T1

    def _pil_katsayilari(self, H: np.ndarray):
        """PIL.Image.transform TERS eslemeyi ister: cikti (X,Y) -> girdi (x,y).

            x = (a X + b Y + c) / (g X + h Y + 1)
            y = (d X + e Y + f) / (g X + h Y + 1)

        Image.PERSPECTIVE sekiz katsayi alir. yaw=pitch=0 iken g=h=0 olur
        ve donusum tam olarak AFFINE'e indirgenir; tek kod yolu yeter.
        """
        Hi = np.linalg.inv(H)
        Hi = Hi / Hi[2, 2]
        return (float(Hi[0, 0]), float(Hi[0, 1]), float(Hi[0, 2]),
                float(Hi[1, 0]), float(Hi[1, 1]), float(Hi[1, 2]),
                float(Hi[2, 0]), float(Hi[2, 1]))

    def _kutular(self, boxes, H: np.ndarray):
        """Kutular DORT KOSEDEN yeniden hesaplanir.

        Homografi altinda dikdortgen genel bir dortgene (yamuga) doner.
        Etiket eksene hizali olmak zorunda oldugu icin o dortgenin SINIR
        KUTUSU alinir - insan etiketleyici de ayni seyi yapardi.

        Yan etki ve amac: kutu orani degisir. 4.70 oranli bir plaka 25
        derece roll ile ~1.6'ya duser; yaw ayrica genisligi kisaltir ve
        iki ucu farkli yukseklige getirir. Egitim verisinin oran dagilimi
        boylece genisler - V3'un kor noktasi tam burasiydi.
        """
        if not len(boxes):
            return boxes
        b = np.asarray(boxes, dtype=np.float64)
        xc = b[:, 0] * self.canvas
        yc = b[:, 1] * self.canvas
        hw = b[:, 2] * self.canvas / 2.0
        hh = b[:, 3] * self.canvas / 2.0

        def _sinir(px, py):
            w = H[2, 0] * px + H[2, 1] * py + H[2, 2]
            X = (H[0, 0] * px + H[0, 1] * py + H[0, 2]) / w
            Y = (H[1, 0] * px + H[1, 1] * py + H[1, 2]) / w
            return X.min(axis=1), Y.min(axis=1), X.max(axis=1), Y.max(axis=1)

        # (N,4) dort kose: sol-ust, sag-ust, sag-alt, sol-alt
        px = xc[:, None] + np.stack([-hw, hw, hw, -hw], axis=1)
        py = yc[:, None] + np.stack([-hh, -hh, hh, hh], axis=1)
        x0, y0, x1, y1 = _sinir(px, py)

        if self.kutu_yontemi == "uyarli":
            # zaten egik kutular: kose (ust sinir) ile ic elips kutusu
            # arasinda elips_agirligi kadar elipse kay. Olculen (4.7:1 plaka,
            # egim 10-30, roll +-5..20): gercek kutuyla ort. IoU kose 0.679,
            # 0.5 karisim 0.725, saf elips 0.730. Varsayilan 0.5: fark
            # kucuk, ama GERCEKTEN kare/dusuk oranli duz plakalarda (motosiklet,
            # iki satirli) elips kutuyu kuculttugu icin risk yariya iner.
            # Duz kutular (oran >= ar_duz) etkilenmez.
            oran = hw / np.maximum(hh, 1e-9)
            egik = oran < self.ar_duz
            if egik.any():
                t = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
                ex = xc[:, None] + hw[:, None] * np.cos(t)[None, :]
                ey = yc[:, None] + hh[:, None] * np.sin(t)[None, :]
                e0, f0, e1, f1 = _sinir(ex, ey)
                a = self.elips_agirligi
                x0 = np.where(egik, (1 - a) * x0 + a * e0, x0)
                y0 = np.where(egik, (1 - a) * y0 + a * f0, y0)
                x1 = np.where(egik, (1 - a) * x1 + a * e1, x1)
                y1 = np.where(egik, (1 - a) * y1 + a * f1, y1)

        out = np.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], axis=1)
        return (out / self.canvas).astype(np.float32)

    def _kutu_durumu(self, boxes):
        """(tamamen_disarida, kismen_kesilmis) maskeleri."""
        if not len(boxes):
            bos = np.zeros((0,), dtype=bool)
            return bos, bos
        x0 = (boxes[:, 0] - boxes[:, 2] / 2)
        x1 = (boxes[:, 0] + boxes[:, 2] / 2)
        y0 = (boxes[:, 1] - boxes[:, 3] / 2)
        y1 = (boxes[:, 1] + boxes[:, 3] / 2)
        tol = 1e-6
        disarida = (x1 <= tol) | (x0 >= 1 - tol) | (y1 <= tol) | (y0 >= 1 - tol)
        kesik = ((x0 < -tol) | (x1 > 1 + tol) |
                 (y0 < -tol) | (y1 > 1 + tol)) & ~disarida
        return disarida, kesik

    def _cakisma_var(self, boxes) -> bool:
        """Donusum bir kutuyu HUCRESIZ birakiyor mu (Dataset'in kuraliyla)."""
        if len(boxes) < 2:
            return False
        mode, radius, cap = self.atama
        _, _, _, kayip = LB.assign_cells(boxes, grid=self.grid, mode=mode,
                                         radius=radius, max_radius_cells=cap)
        return bool(kayip)

    def _affine_dene(self, img, boxes, valid):
        """En fazla max_retries kez ornekler. Basarisizsa (None,None,None)."""
        s_ust = self._olcek_ust(boxes)
        for deneme in range(self.max_retries):
            s = random.uniform(self.scale[0], s_ust)
            tx = random.uniform(-self.shift, self.shift) * self.canvas
            ty = random.uniform(-self.shift, self.shift) * self.canvas
            roll = self._aci("roll", self.rotate)
            kesme = self._aci("shear", self.shear)
            yaw = self._aci("yaw", self.yaw)
            pitch = self._aci("pitch", self.pitch)
            H = self._homografi(s, roll, kesme, yaw, pitch, tx, ty)

            yeni = self._kutular(boxes, H)
            disarida, kesik = self._kutu_durumu(yeni)

            if kesik.any():
                self.sayac.red_kirpilma += 1
                self.sayac.yeniden_deneme += 1
                continue

            kalan = yeni[~disarida] if len(yeni) else yeni
            if self.max_plaka_px is not None and len(kalan):
                sinir = max(self.max_plaka_px,
                            float(np.max(boxes[:, 2])) * self.canvas)
                if float(np.max(kalan[:, 2])) * self.canvas > sinir + 1e-6:
                    self.sayac.red_genislik += 1
                    self.sayac.yeniden_deneme += 1
                    continue
            if self._cakisma_var(kalan):
                self.sayac.red_cakisma += 1
                self.sayac.yeniden_deneme += 1
                continue

            # kabul edildi: goruntuyu ve maskeyi ayni donusumle tasi
            k = self._pil_katsayilari(H)
            kaynak = img
            if self.antialias and s < 1.0:
                sigma = (1.0 / s - 1.0) / 2.0
                if sigma >= 0.3:
                    kaynak = img.filter(ImageFilter.GaussianBlur(radius=sigma))
            img2 = kaynak.transform((self.canvas, self.canvas), Image.PERSPECTIVE,
                                 k, resample=self.resample,
                                 fillcolor=(self.pad_value,) * 3)
            vm = Image.fromarray(valid.astype(np.uint8) * 255)
            vm = vm.transform((self.canvas, self.canvas), Image.PERSPECTIVE, k,
                              resample=Image.NEAREST, fillcolor=0)
            valid2 = np.asarray(vm) > 127

            self.sayac.kutu_silindi += int(disarida.sum())
            return img2, kalan, valid2

        return None, None, None

    def _renk(self, img, valid):
        """Parlaklik, kontrast, doygunluk. Dolgu rengi KORUNUR."""
        for Enh in (ImageEnhance.Brightness, ImageEnhance.Contrast,
                    ImageEnhance.Color):
            img = Enh(img).enhance(random.uniform(*self.color_range))

        # V3: renk islemi dolgu rengini degistirmemeli
        arr = np.asarray(img).copy()
        arr[~valid] = self.pad_value
        return Image.fromarray(arr)

    # --------------------------------------------------------------- cagri

    def __call__(self, img: Image.Image, boxes, valid_px):
        self.sayac.cagri += 1
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        valid_px = np.asarray(valid_px, dtype=bool)

        if random.random() < self.flip_p:
            img, boxes, valid_px = self._flip(img, boxes, valid_px)
            self.sayac.flip += 1

        if random.random() < self.affine_p:
            img2, boxes2, valid2 = self._affine_dene(img, boxes, valid_px)
            if img2 is None:
                self.sayac.affine_vazgecildi += 1   # artirma uygulanmaz
            else:
                img, boxes, valid_px = img2, boxes2, valid2
                self.sayac.affine += 1

        if random.random() < self.color_p:
            img = self._renk(img, valid_px)
            self.sayac.renk += 1

        return img, boxes.astype(np.float32), valid_px


# ------------------------------------------------------------------- cizim

def draw(root, split="train", index=0, n=6, seed=0, aug=None):
    """Ayni goruntunun n artirilmis surumunu cizer. V3: artirilmis ornekler,
    maskeler ve sinir kosullari gorsel kontrol edilir."""
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt
    import torch

    import dataset as DS

    aug = aug or Augment()
    random.seed(seed)

    ds0 = DS.PlateDataset(root, split, augment=None)
    ds1 = DS.PlateDataset(root, split, augment=aug, collision="warn")

    satir = (n + 3) // 3 + 1
    fig, axes = plt.subplots(satir, 3, figsize=(16, 5.4 * satir))
    axes = np.atleast_1d(axes).ravel()

    for i, ax in enumerate(axes[:n + 1]):
        s = ds0[index] if i == 0 else ds1[index]
        ax.imshow(s["image"].permute(1, 2, 0).numpy())

        gt = s["boxes"]
        r, c = torch.where(s["target"][DS.CH_OBJ] > 0.5)
        for bx in LB.boxes_to_pixels(gt.numpy(), 960, 960):
            ax.add_patch(mp.Rectangle((bx[0], bx[1]), bx[2] - bx[0],
                                      bx[3] - bx[1], fill=False,
                                      ec="lime", lw=2.5))
        for rr, cc in zip(r.tolist(), c.tolist()):
            ax.plot(cc * 8 + 4, rr * 8 + 4, "o", ms=6, mfc="none",
                    mec="red", mew=1.5)

        m = s["valid_mask"].numpy()
        if m.any():
            yy, xx = np.where(m)
            ax.add_patch(mp.Rectangle((xx.min() * 8, yy.min() * 8),
                                      (xx.max() - xx.min() + 1) * 8,
                                      (yy.max() - yy.min() + 1) * 8,
                                      fill=False, ec="yellow", lw=1.4, ls="--"))
        ax.set_title("ORIJINAL" if i == 0 else f"artirilmis {i}  "
                     f"(gecerli %{100*m.mean():.0f}, kutu {len(gt)})", fontsize=9)
        ax.axis("off")
    for ax in axes[n + 1:]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    print(aug.sayac.rapor())


# ------------------------------------------------------------------ testler

def _kare_tuval(w=960):
    """Gercek bolgesi ortada olan sahte bir letterbox tuvali."""
    arr = np.full((w, w, 3), LB.PAD_VALUE, np.uint8)
    valid = np.zeros((w, w), bool)
    y0, y1 = 120, 840
    arr[y0:y1] = 40
    arr[y0:y1, ::40] = 220                    # yon anlasilsin diye dikey cizgiler
    valid[y0:y1, :] = True
    return Image.fromarray(arr), valid


def _test_flip():
    img, valid = _kare_tuval()
    a = Augment(flip_p=1.0, affine_p=0.0, color_p=0.0)
    b = np.array([[0.30, 0.60, 0.16, 0.035]], np.float32)
    im2, b2, v2 = a(img, b, valid)
    assert abs(b2[0, 0] - 0.70) < 1e-6, b2
    assert np.allclose(b2[0, 1:], b[0, 1:])
    assert np.array_equal(np.asarray(im2), np.asarray(img)[:, ::-1])
    assert np.array_equal(v2, valid[:, ::-1])
    print(f"  flip: xc {b[0,0]:.2f} -> {b2[0,0]:.2f}, goruntu ve maske de aynalandi")


def _test_affine_kimlik():
    a = Augment(flip_p=0, affine_p=1.0, color_p=0, scale=(1.0, 1.0), shift=0.0,
                rotate=0.0, shear=0.0, yaw=0.0, pitch=0.0)
    img, valid = _kare_tuval()
    b = np.array([[0.40, 0.55, 0.16, 0.035]], np.float32)
    im2, b2, v2 = a(img, b, valid)
    assert np.allclose(b2, b, atol=1e-6), (b, b2)
    fark = np.abs(np.asarray(im2).astype(int) - np.asarray(img).astype(int)).max()
    assert fark == 0, fark
    assert np.array_equal(v2, valid)
    print("  affine kimlik (s=1, t=0): goruntu, kutu ve maske degismedi")


def _test_affine_bilinen():
    """s=1.1, tx=+48 px: merkez tuval ortasina gore olceklenip kayar."""
    a = Augment(flip_p=0, affine_p=1.0, color_p=0, scale=(1.1, 1.1), shift=0.0,
                rotate=0.0, shear=0.0, yaw=0.0, pitch=0.0)
    a.shift = 0.05
    random.seed(1)
    img, valid = _kare_tuval()
    b = np.array([[0.40, 0.50, 0.16, 0.035]], np.float32)

    # katsayilari dogrudan dogrula (donme/kesme/yaw yok -> saf olcek)
    s, tx, ty = 1.1, 48.0, -24.0
    H = a._homografi(s, 0.0, 0.0, 0.0, 0.0, tx, ty)
    y = a._kutular(b, H)
    bekl_x = (1.1 * (0.40 * 960 - 480) + 480 + 48) / 960
    bekl_y = (1.1 * (0.50 * 960 - 480) + 480 - 24) / 960
    assert abs(y[0, 0] - bekl_x) < 1e-6 and abs(y[0, 1] - bekl_y) < 1e-6
    assert abs(y[0, 2] - 0.16 * 1.1) < 1e-6
    # goruntu donusumu kutuyla ayni yone gitmeli
    k = a._pil_katsayilari(H)
    im2 = img.transform((960, 960), Image.PERSPECTIVE, k,
                        resample=Image.BILINEAR, fillcolor=(114,) * 3)
    sat_once = np.where(np.asarray(img)[:, 480, 0] != 114)[0]
    sat_sonra = np.where(np.asarray(im2)[:, 480, 0] != 114)[0]
    merkez_once = (sat_once.min() + sat_once.max()) / 2
    merkez_sonra = (sat_sonra.min() + sat_sonra.max()) / 2
    assert merkez_sonra < merkez_once, (merkez_once, merkez_sonra)  # ty<0 -> yukari
    print(f"  affine s=1.1 tx=+48 ty=-24: kutu ({b[0,0]:.3f},{b[0,1]:.3f}) -> "
          f"({y[0,0]:.3f},{y[0,1]:.3f}), goruntu de yukari kaydi")


def _test_goruntu_kutu_uyumu():
    """EN KRITIK TEST: goruntu donusumu ile kutu donusumu ayni seyi yapiyor mu.

    Beyaz bir dikdortgen cizilir, donusturulur, beyaz piksellerin sinir
    kutusu hesaplanan kutuyla karsilastirilir. Uyusmazsa etiketler
    goruntuyle hizasiz olur ve bu SESSIZ bir hatadir: egitim calisir,
    loss duser, model yanlis ogrenir.
    """
    a = Augment()
    C = a.canvas
    kutu = np.array([[0.50, 0.50, 0.1799, 0.0378]], np.float32)

    def sahne(k):
        arr = np.full((C, C, 3), a.pad_value, np.uint8)
        xc, yc, w, h = k
        arr[int(round((yc - h / 2) * C)):int(round((yc + h / 2) * C)),
            int(round((xc - w / 2) * C)):int(round((xc + w / 2) * C))] = 255
        return Image.fromarray(arr)

    en_buyuk = 0.0
    for roll in (-25, 0, 25):
        for kesme in (-8, 0, 8):
            for yaw in (-30, 0, 30):
                for pitch in (-15, 0, 15):
                    s = 1.05
                    H = a._homografi(s, roll, kesme, yaw, pitch, 0.0, 0.0)
                    hesap = a._kutular(kutu, H)[0]
                    k = a._pil_katsayilari(H)
                    im2 = sahne(kutu[0]).transform(
                        (C, C), Image.PERSPECTIVE, k, resample=Image.BILINEAR,
                        fillcolor=(a.pad_value,) * 3)
                    m = (np.asarray(im2).astype(np.int16) > 200).all(axis=2)
                    ys, xs = np.where(m)
                    olc = np.array([(xs.min() + xs.max() + 1) / 2 / C,
                                    (ys.min() + ys.max() + 1) / 2 / C,
                                    (xs.max() + 1 - xs.min()) / C,
                                    (ys.max() + 1 - ys.min()) / C])
                    en_buyuk = max(en_buyuk,
                                   float(np.abs(hesap - olc).max() * C))
    print(f"  81 donusum (roll x kesme x yaw x pitch): en buyuk sapma "
          f"{en_buyuk:.2f} px (stride 8)")
    assert en_buyuk < 3.0, en_buyuk


def _test_donme_oran():
    """Donme kutu oranini dusurmeli - V3'un kor noktasi tam burasiydi."""
    a = Augment()
    kutu = np.array([[0.5, 0.5, 0.1799, 0.0378]], np.float32)   # oran 4.76
    oranlar = []
    for roll in (0, 10, 20, 25):
        H = a._homografi(1.0, roll, 0.0, 0.0, 0.0)
        b = a._kutular(kutu, H)[0]
        oranlar.append(b[2] / b[3])
    print("  roll (derece) -> kutu orani : " +
          "  ".join(f"{g}deg {o:.2f}" for g, o in zip((0, 10, 20, 25), oranlar)))
    assert oranlar[0] > 4.5, oranlar[0]
    assert oranlar[-1] < 2.5, oranlar[-1]

    # uctan uca: artirilmis dagilimda dusuk oranli kutular gercekten olusuyor mu
    random.seed(1)
    img, valid = _kare_tuval()
    o = []
    for _ in range(300):
        _, b2, _ = a(img, kutu.copy(), valid)
        if len(b2):
            o.append(b2[0, 2] / b2[0, 3])
    o = np.array(o)
    print(f"  300 cagri: oran P5 {np.percentile(o,5):.2f}  min {o.min():.2f}  "
          f"<2.5 olan %{100*(o<2.5).mean():.0f}")
    assert o.min() < 2.5


def _test_perspektif_yamuk():
    """Yaw YAMUK uretmeli; kesme yalnizca paralelkenar uretir.

    Ayirt edici olcut: dikdortgenin sol ve sag kenarlarinin uzunlugu.
      - afin (donme + kesme): iki kenar ESIT kalir, paralellik korunur
      - projektif (yaw): uzak kenar kisalir, yakin kenar uzar

    Araci yandan fotograflayinca olan sey ikincisidir. V3'un kor noktasi
    da buydu: plaka yamuk goruntuydu, model hic yamuk plaka gormemisti.
    """
    a = Augment()
    C = a.canvas
    kutu = np.array([[0.5, 0.5, 0.30, 0.10]], np.float32)   # buyuk, olcmesi kolay

    def kenarlar(H):
        xc, yc = 0.5 * C, 0.5 * C
        hw, hh = 0.30 * C / 2, 0.10 * C / 2
        kose = np.array([[xc - hw, yc - hh], [xc + hw, yc - hh],
                         [xc + hw, yc + hh], [xc - hw, yc + hh]])
        w = H[2, 0] * kose[:, 0] + H[2, 1] * kose[:, 1] + H[2, 2]
        X = (H[0, 0] * kose[:, 0] + H[0, 1] * kose[:, 1] + H[0, 2]) / w
        Y = (H[1, 0] * kose[:, 0] + H[1, 1] * kose[:, 1] + H[1, 2]) / w
        sol = math.hypot(X[3] - X[0], Y[3] - Y[0])      # sol-ust -> sol-alt
        sag = math.hypot(X[2] - X[1], Y[2] - Y[1])      # sag-ust -> sag-alt
        return sol, sag

    sol_a, sag_a = kenarlar(a._homografi(1.0, 20.0, 8.0, 0.0, 0.0))
    sol_p, sag_p = kenarlar(a._homografi(1.0, 0.0, 0.0, 30.0, 0.0))
    afin_fark = abs(sol_a - sag_a) / sol_a
    pers_fark = abs(sol_p - sag_p) / sol_p

    print(f"  afin (roll 20 + kesme 8): sol {sol_a:.1f} px, sag {sag_a:.1f} px"
          f"  -> fark %{100*afin_fark:.2f}")
    print(f"  yaw 30 derece          : sol {sol_p:.1f} px, sag {sag_p:.1f} px"
          f"  -> fark %{100*pers_fark:.1f}")
    assert afin_fark < 1e-9, afin_fark          # afin paralelligi korur
    assert pers_fark > 0.10, pers_fark          # yaw belirgin yamuk uretmeli

    # kutu orani: yaw genisligi de kisaltmali
    o0 = a._kutular(kutu, a._homografi(1.0, 0, 0, 0, 0))[0]
    o1 = a._kutular(kutu, a._homografi(1.0, 0, 0, 30, 0))[0]
    print(f"  kutu orani: yaw 0 -> {o0[2]/o0[3]:.2f}   "
          f"yaw 30 -> {o1[2]/o1[3]:.2f}")
    assert o1[2] < o0[2]


def _test_dolgu_rengi():
    a = Augment(flip_p=0, affine_p=0, color_p=1.0, color_range=(1.2, 1.2))
    img, valid = _kare_tuval()
    b = np.array([[0.4, 0.5, 0.16, 0.035]], np.float32)
    im2, _, _ = a(img, b, valid)
    arr = np.asarray(im2)
    assert (arr[~valid] == LB.PAD_VALUE).all(), arr[~valid].max()
    assert not np.array_equal(arr[valid], np.asarray(img)[valid])
    print("  renk: dolgu 114 kaldi, gercek bolge degisti")


def _test_kirpilma_reddi():
    """Kismen kesilen kutu uretirse donusum reddedilir (V3 bolum 8).

    xc=0.80, w=0.12, s=1.5 -> yeni xc=0.95, w=0.18 -> x1=1.04 (disarida),
    x0=0.86 (iceride). Yani KISMEN kesilmis: her denemede reddedilmeli.
    """
    # yalniz olcek acik: bu test REDDETME mekanizmasini olcuyor, donme ve
    # perspektif kutuyu kucultup kenardan kacirabilir
    a = Augment(flip_p=0, affine_p=1.0, color_p=0, scale=(1.5, 1.5),
                shift=0.05, rotate=0.0, shear=0.0, yaw=0.0, pitch=0.0,
                max_retries=5)
    img, valid = _kare_tuval()
    b = np.array([[0.80, 0.50, 0.12, 0.03]], np.float32)
    random.seed(0)
    _, b2, _ = a(img, b, valid)
    assert a.sayac.red_kirpilma == 5, a.sayac
    assert a.sayac.affine_vazgecildi == 1, a.sayac
    assert np.allclose(b2, b)                     # artirma uygulanmadi
    print("  kismen kesilme: 5 deneme reddedildi, affine atlandi, kutu korundu")


def _test_tamamen_disarida():
    """Tamamen tuval disina cikan kutu KALDIRILIR, donusum reddedilmez.

    xc=0.93, w=0.12, s=1.5 -> yeni x0=1.055 > 1, yani kare tamamen disarida.
    Gercekten nesnesiz kalan goruntu gecerli bir negatif ornektir.
    """
    a = Augment(flip_p=0, affine_p=1.0, color_p=0, scale=(1.5, 1.5),
                shift=0.0, rotate=0.0, shear=0.0, yaw=0.0, pitch=0.0,
                max_retries=5)
    img, valid = _kare_tuval()
    b = np.array([[0.93, 0.50, 0.12, 0.03]], np.float32)
    random.seed(0)
    _, b2, _ = a(img, b, valid)
    assert len(b2) == 0, b2
    assert a.sayac.kutu_silindi == 1 and a.sayac.affine == 1
    assert a.sayac.red_kirpilma == 0
    print("  tamamen disarida: kutu silindi, donusum kabul edildi "
          "(nesnesiz goruntu gecerli negatif)")


def _test_cakisma_reddi():
    """Kucultme iki kutuyu ayni hucreye dusurursa reddedilmeli."""
    # donme/kesme kapali: bu test cakisma REDDI mekanizmasini olcuyor,
    # donmus iki kutu birbirinden capraz ayrilip cakismayi kacirabilir
    a = Augment(flip_p=0, affine_p=1.0, color_p=0, scale=(0.9, 0.9),
                shift=0.0, rotate=0.0, shear=0.0, yaw=0.0, pitch=0.0,
                max_retries=5)
    img, valid = _kare_tuval()
    # merkezleri 8 pikselden biraz uzak; 0.9 ile kuculunce ayni hucreye duser
    b = np.array([[0.5000, 0.5000, 0.02, 0.004],
                  [0.5090, 0.5000, 0.02, 0.004]], np.float32)
    random.seed(0)
    _, b2, _ = a(img, b, valid)
    assert a.sayac.red_cakisma >= 1, a.sayac
    print(f"  cakisma reddi: {a.sayac.red_cakisma} deneme reddedildi "
          f"(affine {'atlandi' if a.sayac.affine_vazgecildi else 'uygulandi'})")


def _test_kutular_iceride():
    """Normal ayarlarla uretilen hicbir kutu tuvali tasmamali."""
    a = Augment()
    img, valid = _kare_tuval()
    random.seed(7)
    en_kotu = -1.0
    for _ in range(300):
        b = np.array([[random.uniform(.2, .8), random.uniform(.25, .75),
                       0.17, 0.036]], np.float32)
        _, b2, _ = a(img, b, valid)
        if not len(b2):
            continue
        x0 = (b2[:, 0] - b2[:, 2] / 2).min()
        x1 = (b2[:, 0] + b2[:, 2] / 2).max()
        y0 = (b2[:, 1] - b2[:, 3] / 2).min()
        y1 = (b2[:, 1] + b2[:, 3] / 2).max()
        en_kotu = max(en_kotu, max(-x0, x1 - 1, -y0, y1 - 1))
    assert en_kotu <= 1e-6, en_kotu
    print(f"  300 ornek: en buyuk tasma {en_kotu:.2e} (<=0 olmali)")
    print("  " + a.sayac.rapor().replace("\n", "\n  "))


def _test_dataset_ile():
    import tempfile
    from pathlib import Path

    import torch

    import dataset as DS

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "train" / "images").mkdir(parents=True)
        (tmp / "train" / "labels").mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (1280, 720), (40 + 30 * i, 70, 90)).save(
                tmp / "train" / "images" / f"{i}.jpg")
            (tmp / "train" / "labels" / f"{i}.txt").write_text(
                f"0 {0.35 + 0.1*i:.6f} 0.55 0.164 0.062\n")

        a = Augment()
        random.seed(3)
        ds = DS.PlateDataset(tmp, "train", augment=a, collision="error")
        for _ in range(40):
            s = ds[random.randrange(4)]
            assert s["image"].shape == (3, 960, 960)
            assert s["target"].shape == (5, 120, 120)
            npos = int(s["target"][DS.CH_OBJ].sum())
            assert npos == len(s["boxes"])
            if npos:
                r, c = torch.where(s["target"][DS.CH_OBJ] > 0.5)
                assert s["valid_mask"][r, c].all()
            # gecersiz bolge hala dolgu renginde olmali.
            # NOT: olcek 1.8'e cikabildigi icin goruntu tuvali tamamen
            # doldurabiliyor; "kose her zaman dolgudur" varsayimi artik
            # gecersiz. Gecersiz hucre VARSA ona bakiyoruz.
            vm = s["valid_mask"].numpy()
            gec = ~vm
            # valid_mask hucre MERKEZINE bakiyor, yani sinirdaki bir hucre
            # yari gercek yari dolgu olabilir. Ic kisimdan bir hucre sec:
            ic = (gec[1:-1, 1:-1] & gec[:-2, 1:-1] & gec[2:, 1:-1]
                  & gec[1:-1, :-2] & gec[1:-1, 2:])
            if ic.any():
                gr, gc = np.argwhere(ic)[0] + 1
                blok = s["image"][:, gr*8:(gr+1)*8, gc*8:(gc+1)*8]
                assert abs(float(blok.mean()) - LB.PAD_VALUE / 255) < 1e-3, \
                    f"gecersiz hucre dolgu renginde degil: {float(blok.mean())}"
        print("  Dataset ile 40 ornek: hedef, maske ve dolgu tutarli")
        print("  " + a.sayac.rapor().replace("\n", "\n  "))


def _test_uyarli_kutu():
    """Zaten egik plaka: 'uyarli' kutu gercek kutuya 'kose'den daha yakin.

    Gercek: 4.7:1 dikdortgen theta0 kadar egik; etiket onun eksene hizali
    kutusu. Artirma roll ekler -> GERCEK yeni kutu = (theta0+roll) egik
    dikdortgenin kutusu. Kose yontemi etiketin bos kosegenlerini de
    dondurdugu icin buyuk cikar.
    """
    a_k = Augment(kutu_yontemi="kose")
    a_u = Augment(kutu_yontemi="uyarli")
    C = 960.0
    pw, ph = 160.0, 34.0

    def dik_kutu(theta):
        t = math.radians(theta)
        W = pw * abs(math.cos(t)) + ph * abs(math.sin(t))
        Hh = pw * abs(math.sin(t)) + ph * abs(math.cos(t))
        return np.array([[0.5, 0.5, W / C, Hh / C]], np.float32)

    def iou(a, b):
        ax0, ax1 = a[0] - a[2] / 2, a[0] + a[2] / 2
        ay0, ay1 = a[1] - a[3] / 2, a[1] + a[3] / 2
        bx0, bx1 = b[0] - b[2] / 2, b[0] + b[2] / 2
        by0, by1 = b[1] - b[3] / 2, b[1] + b[3] / 2
        iw = max(0, min(ax1, bx1) - max(ax0, bx0))
        ih = max(0, min(ay1, by1) - max(ay0, by0))
        return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih)

    sonuc = []
    for th0 in (15, 25):
        for roll in (-20, -10, 10, 20):
            etiket = dik_kutu(th0)
            assert etiket[0, 2] / etiket[0, 3] < 3.0        # egik sayiliyor
            H = a_k._homografi(1.0, roll, 0, 0, 0)
            gercek = dik_kutu(th0 + roll)[0]
            ik = iou(a_k._kutular(etiket, H)[0], gercek)
            iu = iou(a_u._kutular(etiket, H)[0], gercek)
            sonuc.append((ik, iu))
    ik = np.mean([x[0] for x in sonuc])
    iu = np.mean([x[1] for x in sonuc])
    # duz plaka: iki yontem ayni olmali
    duz = dik_kutu(0)
    H = a_k._homografi(1.0, 20, 0, 0, 0)
    assert np.allclose(a_k._kutular(duz, H), a_u._kutular(duz, H))
    print(f"  egik plaka + roll, gercek kutuyla ortalama IoU: kose {ik:.3f}  "
          f"uyarli {iu:.3f}  (duz plakada ikisi ayni)")
    assert iu > ik, (ik, iu)


def _test_olcek_siniri():
    a = Augment(max_plaka_px=320.0)
    genis = np.array([[0.5, 0.5, 0.30, 0.06]], np.float32)     # 288 px
    dar = np.array([[0.5, 0.5, 0.10, 0.02]], np.float32)       # 96 px
    cok = np.array([[0.5, 0.5, 0.80, 0.16]], np.float32)       # 768 px
    assert abs(a._olcek_ust(genis) - 320 / 288) < 1e-6
    assert a._olcek_ust(dar) == 1.8
    assert a._olcek_ust(cok) == 0.5                            # alt sinirin altina inmez
    assert Augment(max_plaka_px=None)._olcek_ust(genis) == 1.8
    # uctan uca, DONME VE YAW ACIKKEN: 288 px plaka 320 px'i asmamali
    random.seed(0)
    img, valid = _kare_tuval()
    en_genis = 0.0
    for _ in range(400):
        _, b2, _ = Augment(flip_p=0, affine_p=1, color_p=0)(img, genis.copy(), valid)
        if len(b2):
            en_genis = max(en_genis, float(b2[0, 2]) * 960)
    print(f"  olcek ust siniri: 288 px -> {320/288:.3f}, 96 px -> 1.8; "
          f"400 artirmada (donme/yaw acik) en genis {en_genis:.1f} px")
    assert en_genis <= 320.5, en_genis


def _test_antialias():
    """1 px'lik cizgili desen 0.45 olcekte. Dogru sonuc duz gri (~127.5).
    Anti-alias olmadan desen moire'ye (yalanci seritlere) doner: ortalama
    kayar ve std yuksek kalir."""
    arr = np.zeros((960, 960, 3), np.uint8)
    arr[:, ::2] = 255
    img = Image.fromarray(arr)
    valid = np.ones((960, 960), bool)
    sonuc = {}
    for aa in (False, True):
        a = Augment(flip_p=0, affine_p=1, color_p=0, scale=(0.45, 0.45), shift=0,
                    rotate=0, shear=0, yaw=0, pitch=0, antialias=aa)
        im2, _, _ = a._affine_dene(img, np.zeros((0, 4), np.float32), valid)
        orta = np.asarray(im2)[330:630, 330:630, 0].astype(float)
        sonuc[aa] = (abs(orta.mean() - 127.5), orta.std())
    print(f"  0.45 olcekte 1 px desen (dogrusu duz gri 127.5): "
          f"anti-alias yok -> sapma {sonuc[False][0]:.1f}, std {sonuc[False][1]:.1f} | "
          f"var -> sapma {sonuc[True][0]:.1f}, std {sonuc[True][1]:.1f}")
    assert sonuc[True][1] < 0.5 * sonuc[False][1]
    assert sonuc[True][0] < 10


def _test_aci_dagilimi():
    random.seed(0)
    a = Augment()
    u = Augment(aci_dagilimi="uniform")
    n = [a._aci("roll", 25.0) for _ in range(4000)]
    m = [u._aci("roll", 25.0) for _ in range(4000)]
    assert max(abs(x) for x in n) <= 25.0
    sn, su = float(np.std(n)), float(np.std(m))
    print(f"  roll std: normal {sn:.1f} derece, uniform {su:.1f} derece; "
          f"|roll|>15 orani normal %{100*np.mean(np.abs(n)>15):.1f}, "
          f"uniform %{100*np.mean(np.abs(m)>15):.1f}")
    assert 5.0 < sn < 7.0 and su > 13.0          # varsayilan sigma_roll 6


def _test_atama_uyumu():
    """Merkezleri ayni hucrede iki kutu: single'da cakisma, center'da degil."""
    b = np.array([[0.5000, 0.5000, 0.05, 0.010],
                  [0.5020, 0.5020, 0.10, 0.020]], np.float32)
    a = Augment()
    a.ayarla_atama("single", 0.5)
    assert a._cakisma_var(b)
    a.ayarla_atama("center", 0.5)
    assert not a._cakisma_var(b)
    print("  cakisma reddi Dataset'in atama kuralini izliyor (single/center)")


if __name__ == "__main__":
    print("\n[0a] Uyarli kutu")
    _test_uyarli_kutu()
    print("\n[0b] Olcek siniri")
    _test_olcek_siniri()
    print("\n[0c] Anti-alias")
    _test_antialias()
    print("\n[0d] Aci dagilimi")
    _test_aci_dagilimi()
    print("\n[0e] Atama uyumu")
    _test_atama_uyumu()
    print("\n[1] Yatay aynalama")
    _test_flip()
    print("\n[2] Affine kimlik")
    _test_affine_kimlik()
    print("\n[3] Affine bilinen deger")
    _test_affine_bilinen()
    print("\n[4] Goruntu-kutu uyumu")
    _test_goruntu_kutu_uyumu()
    print("\n[5] Donme ve kutu orani")
    _test_donme_oran()
    print("\n[6] Perspektif yamuk")
    _test_perspektif_yamuk()
    print("\n[7] Renk ve dolgu rengi")
    _test_dolgu_rengi()
    print("\n[8] Kirpilma reddi")
    _test_kirpilma_reddi()
    print("\n[9] Tamamen disarida")
    _test_tamamen_disarida()
    print("\n[10] Cakisma reddi")
    _test_cakisma_reddi()
    print("\n[11] Kutular tuval icinde")
    _test_kutular_iceride()
    print("\n[12] Dataset ile")
    _test_dataset_ile()
    print("\nTUM KONTROLLER GECTI\n")
