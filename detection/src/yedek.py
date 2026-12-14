"""yedek.py - dondurme yedek gecisi (test-time augmentation).

Sorun: etiketler eksene hizali. Plaka egik durdugunda (roll) kutusunun
en/boy orani cokuyor - olculen ornek: 30 derece egimde 4.70 -> 1.33.
V3.1 artirmasi orani 1.58'e kadar indiriyor, daha asagisini model hic
gormedi ve objectness skoru gurultu bandinda kaliyor.

Olculen kanit (Tesla fotografi, roll 30.6 derece, yaw 46):
    model plakanin YERINI buluyor - en iyi adayin IoU'su 0.608
    ama skoru 0.0294, yani gurultu bandinda
    kutu regresyon basi genelleme yapmis, objectness basi yapamamis

Cozum: goruntuyu ters yone dondur, plaka duzelsin. Olculen: 30 derece
egik plakayi -30 ile dondurunce kutu orani 1.33 -> 3.17, yani dagilimin
tam icine giriyor. Kutu geri cevrildiginde GT ile IoU 0.982.

Egitim gerektirmez. Maliyeti ortalamada neredeyse sifir: ilk gecis
bulursa donulur, dondurme yalnizca BASARISIZLIKTA calisir.

Kullanim:
    import infer as IN, yedek
    det = IN.Dedektor('.../best.pt', score_thresh=0.15)
    tespitler, aci = yedek.bul(det, 'foto.jpg')
    if aci: print(f"{aci} derece dondurerek bulundu")
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

import config
import letterbox as LB

__all__ = ["bul", "kirp", "dondur", "kutu_geri"]

ACILAR = (-30, 30, -15, 15)      # hepsi denenir; sira artik onemli degil
ORAN_ARALIGI = (1.8, 7.0)        # dondurulmus karede kabul edilen en/boy orani


def _matrisler(W, H, aci_deg):
    a = math.radians(aci_deg)
    ca, sa = math.cos(a), math.sin(a)
    R = np.array([[ca, -sa], [sa, ca]])
    c = np.array([W / 2.0, H / 2.0])
    kose = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    d = (kose - c) @ R.T
    W2 = int(math.ceil(d[:, 0].max() - d[:, 0].min()))
    H2 = int(math.ceil(d[:, 1].max() - d[:, 1].min()))
    return R, c, np.array([W2 / 2.0, H2 / 2.0]), (W2, H2)


def dondur(im: Image.Image, aci_deg: float, dolgu=(114, 114, 114)):
    """Goruntuyu dondurur. Doner: (dondurulmus, geri_donusum_bilgisi).

    PIL.transform TERS eslemeyi ister (cikti -> girdi), bu yuzden donme
    matrisinin tersi veriliyor. Yeni tuval dort koseyi de icine alacak
    kadar buyutulur, hicbir sey kirpilmaz.
    """
    W, H = im.size
    R, c, c2, boyut = _matrisler(W, H, aci_deg)
    Ri = R.T
    t = c - Ri @ c2
    kat = (Ri[0, 0], Ri[0, 1], t[0], Ri[1, 0], Ri[1, 1], t[1])
    im2 = im.transform(boyut, Image.AFFINE, kat,
                       resample=Image.BILINEAR, fillcolor=dolgu)
    return im2, (Ri, t)


def kutu_geri(kutu_px, geri):
    """Dondurulmus karedeki [x0,y0,x1,y1] -> orijinalde eksene hizali kutu.

    Dort kose geri cevrilip sinir kutusu aliniyor. Donmus bir dikdortgenin
    sinir kutusu hep biraz genis olur; bu dogru davranis, cunku orijinal
    karede plaka zaten egik duruyor ve etiket de ayni sekilde cizilirdi.
    """
    Ri, t = geri
    x0, y0, x1, y1 = kutu_px
    k = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    p = k @ Ri.T + t
    return [float(p[:, 0].min()), float(p[:, 1].min()),
            float(p[:, 0].max()), float(p[:, 1].max())]


def _geri_yaz(tespitler, geri, W, H):
    """Tespit sozluklerini orijinal koordinata cevirir.

    kutu_px, kutu_norm ve genislik_px guncelleniyor; infer.kirp ve
    infer.ciz yalnizca kutu_px kullandigi icin ikisi de degisiklik
    olmadan calisir.
    """
    out = []
    for t in tespitler:
        x0, y0, x1, y1 = kutu_geri(t["kutu_px"], geri)
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(W), x1), min(float(H), y1)
        if x1 <= x0 or y1 <= y0:
            continue
        d = dict(t)
        d["yedek_kutu_px"] = list(t["kutu_px"])   # DONDURULMUS karedeki kutu
        d["kutu_px"] = [x0, y0, x1, y1]
        d["kutu_norm"] = [((x0 + x1) / 2) / W, ((y0 + y1) / 2) / H,
                          (x1 - x0) / W, (y1 - y0) / H]
        d["genislik_px"] = x1 - x0
        d["yedek_aci"] = None          # cagiran dolduruyor
        out.append(d)
    return out


def _oran(kutu):
    x0, y0, x1, y1 = kutu
    return (x1 - x0) / max(1e-6, (y1 - y0))


def bul(det, kaynak, acilar=ACILAR, esik=None,
        yedek_esik=None, oran_araligi=ORAN_ARALIGI, hepsini_dene=True):
    """Once normal dene; bulamazsa dondurup tekrar dene.

    yedek_esik   : DONDURULMUS gecis icin ayri, daha yuksek esik.
                   None ise dedektorun esiginin 1.5 kati.
                   Gerekcesi: dondurme yeni yanlis pozitif FIRSATI yaratiyor -
                   tabela, yazi, cikartma belli bir acida genis-yassi bir
                   sekle giriyor ve plakaya benziyor.
    oran_araligi : dondurulmus karedeki kutunun en/boy orani bu araligin
                   disindaysa aday ELENIR. Turk plakasi dogal oran 4.70;
                   yaw ile cos(yaw) kadar sikisir, 50 derecede ~3.0'e iner.
                   Olculen ornekler: Defender 2.99, Tesla 3.24.
    hepsini_dene : True ise BUTUN acilar denenir ve en yuksek skorlu aday
                   secilir. False eski davranis: ilk bulan aci kazanir.

    Doner: (tespitler, kullanilan_aci).  aci 0 -> dondurme gerekmedi,
           None -> hicbir acida kabul edilebilir aday yok.
    """
    im = (kaynak if isinstance(kaynak, Image.Image)
          else LB.load_image(kaynak, expect_upright=False))
    W, H = im.size

    t = det.tahmin(im)
    if esik is not None:
        t = [x for x in t if x["skor"] >= esik]
    if t:
        for x in t:
            x["yedek_aci"] = 0
        return t, 0

    if yedek_esik is None:
        yedek_esik = det.score_thresh * 1.5

    adaylar = []                       # (en_iyi_skor, aci, tespit listesi)
    for aci in acilar:
        im2, geri = dondur(im, aci)
        t = det.tahmin(im2)

        # DONDURULMUS karedeki kutuya gore ele: esik + geometri
        t = [x for x in t
             if x["skor"] >= yedek_esik
             and oran_araligi[0] <= _oran(x["kutu_px"]) <= oran_araligi[1]]
        if not t:
            continue

        t = _geri_yaz(t, geri, W, H)
        for x in t:
            x["yedek_aci"] = aci
        if not t:
            continue

        adaylar.append((max(x["skor"] for x in t), aci, t))
        if not hepsini_dene:
            break

    if not adaylar:
        return [], None

    _, aci, t = max(adaylar, key=lambda a: a[0])
    return t, aci

def kirp(kaynak, tespit: dict, pad: float = config.CROP_PAD) -> Image.Image:
    """OCR kirpimi. Dondurme ile bulunduysa DONDURULMUS kareden kirpar.

    Neden: geri cevrilen kutu eksene hizali olmak zorunda, bu yuzden
    sisiyor. Olculen - 30 derece egik 170x53 px plakada orijinaldeki
    kutu 174x132 px, yani alanin 2.50 KATI; gerisi arka plan ve plaka
    capraz duruyor.

    Dondurulmus karede ise kutu plakayi simsiki sariyor VE plaka duz
    duruyor. Ikisi birden OCR'in isine yarar.

    yedek_aci 0 veya yok ise infer.kirp ile ayni isi yapar.
    """
    im = (kaynak if isinstance(kaynak, Image.Image)
          else LB.load_image(kaynak, expect_upright=False))

    aci = tespit.get("yedek_aci") or 0
    if not aci or "yedek_kutu_px" not in tespit:
        import infer as IN
        return IN.kirp(im, tespit, pad=pad)

    im2, _ = dondur(im, aci)                     # ayni donusum, yeniden
    x0, y0, x1, y1 = tespit["yedek_kutu_px"]
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0 = max(0, int(round(x0 - px)))
    y0 = max(0, int(round(y0 - py)))
    x1 = min(im2.width,  int(round(x1 + px)))
    y1 = min(im2.height, int(round(y1 + py)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"gecersiz kirpim: {(x0, y0, x1, y1)}")
    return im2.crop((x0, y0, x1, y1))


# ------------------------------------------------------------------ testler

def _test_kimlik():
    """aci=0 geri donusumu birebir olmali."""
    W, H = 640, 480
    im = Image.new("RGB", (W, H), (0, 0, 0))
    _, geri = dondur(im, 0.0)
    k = [100.0, 200.0, 180.0, 230.0]
    g = kutu_geri(k, geri)
    assert max(abs(a - b) for a, b in zip(k, g)) < 1e-6, (k, g)
    print("  aci=0: kutu birebir geri geldi")


def _test_geometri():
    """Egik plaka: dondurunce oran dagilima girmeli, kutu geri gelmeli.

    EN KRITIK TEST. Geri donusum yanlissa OCR yanlis yerden kirpar ve
    bu SESSIZ bir hatadir: tespit "bulundu" gorunur, kirpim bos cikar.
    """
    from PIL import ImageDraw
    W, H, EGIM = 2047, 1536, 30.0
    im = Image.new("RGB", (W, H), (30, 30, 30))
    cx, cy, pw, ph = 220, 1172, 170, 53
    a = math.radians(EGIM)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    k = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2],
                  [pw / 2, ph / 2], [-pw / 2, ph / 2]]) @ R.T + [cx, cy]
    ImageDraw.Draw(im).polygon([tuple(v) for v in k], fill=(255, 255, 255))
    GT = [k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()]

    def iou(A, B):
        ix0, iy0 = max(A[0], B[0]), max(A[1], B[1])
        ix1, iy1 = min(A[2], B[2]), min(A[3], B[3])
        it = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        return it / ((A[2]-A[0])*(A[3]-A[1]) + (B[2]-B[0])*(B[3]-B[1]) - it)

    print(f"  egik plaka {pw}x{ph} px, egim {EGIM:.0f} derece")
    print(f"  GT kutu orani {(GT[2]-GT[0])/(GT[3]-GT[1]):.2f}  "
          f"(V3.1'in gordugu en dusuk: 1.58)")
    print(f"  {'aci':>5} {'dondurulmus oran':>18} {'geri IoU':>9}")
    en_iyi = 0.0
    for aci in (0, -15, -25, -30, -40):
        im2, geri = dondur(im, aci)
        m = (np.asarray(im2).astype(np.int16) > 200).all(axis=2)
        ys, xs = np.where(m)
        kutu = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        oran = (kutu[2] - kutu[0]) / (kutu[3] - kutu[1])
        g = iou(GT, kutu_geri(kutu, geri))
        if aci == -30:
            en_iyi = g
        print(f"  {aci:>5} {oran:>18.2f} {g:>9.3f}")
    assert en_iyi > 0.95, en_iyi


def _test_kirpim():
    """Dondurulmus kareden kirpim, orijinalden kirpimdan KUCUK olmali."""
    from PIL import ImageDraw
    W, H, EGIM = 1200, 900, 30.0
    im = Image.new("RGB", (W, H), (30, 30, 30))
    cx, cy, pw, ph = 600, 450, 170, 53
    a = math.radians(EGIM)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    k = np.array([[-pw/2, -ph/2], [pw/2, -ph/2],
                  [pw/2, ph/2], [-pw/2, ph/2]]) @ R.T + [cx, cy]
    ImageDraw.Draw(im).polygon([tuple(v) for v in k], fill=(255, 255, 255))

    im2, geri = dondur(im, -EGIM)
    m = (np.asarray(im2).astype(np.int16) > 200).all(axis=2)
    ys, xs = np.where(m)
    dk = [float(xs.min()), float(ys.min()), float(xs.max()+1), float(ys.max()+1)]

    sahte = {"kutu_px": kutu_geri(dk, geri), "yedek_kutu_px": dk,
             "yedek_aci": -EGIM}
    import infer as IN
    eski = IN.kirp(im, sahte, pad=0.0)
    yeni = kirp(im, sahte, pad=0.0)
    ae, ay = eski.size[0]*eski.size[1], yeni.size[0]*yeni.size[1]
    print(f"  orijinalden kirpim  {eski.size[0]:>4} x {eski.size[1]:<4} "
          f"alan {ae:>6}  oran {eski.size[0]/eski.size[1]:.2f}")
    print(f"  dondurulmusten      {yeni.size[0]:>4} x {yeni.size[1]:<4} "
          f"alan {ay:>6}  oran {yeni.size[0]/yeni.size[1]:.2f}")
    print(f"  alan kazanci: {ae/ay:.2f}x daha kucuk")
    assert ay < ae * 0.6, (ae, ay)


if __name__ == "__main__":
    print("\n[1] Kimlik")
    _test_kimlik()
    print("\n[2] Geometri")
    _test_geometri()
    print("\n[3] Kirpim sikligi")
    _test_kirpim()
    print("\nTUM KONTROLLER GECTI\n")
