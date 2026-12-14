"""
infer.py - Plaka Tespit Sistemi V3, cikarim

Tek goruntu veya klasor -> plaka kutulari, ORIJINAL fotograf koordinatinda.

Cikarim sirasi (V3 bolum 3, her yerde ayni):
    ham cikti -> valid_mask -> skor esigi -> top-k -> NMS -> ters letterbox

Siranin iki kritik yeri var:
  * valid_mask EN BASTA. Dolguda cikan yuksek skorlu bir tahmin NMS'te
    gercek plakayi bastirabilir; maske sonradan uygulanirsa is isten gecer.
  * ters letterbox EN SONDA. Model yalnizca 960x960 tuvali gorur, cevabini
    tuval koordinatinda verir. Atlanirsa kutu hem dolgu kadar kayar hem de
    olcek kadar kisa kalir.

Esikler: V3 degerlendirmesinde secildi (runs/v3_ana/best.pt, epoch 74):
    F1 tepesi skor 0.20, secilen F2 esigi 0.15 (recall 2x agirlikli),
    NMS 0.5. Test: AP@0.5 0.9907, recall 0.985, precision 0.956,
    ortalama IoU 0.915 (200 kutu).

    V3.3 UYARISI: bu esikler O MODELE aittir. QFL (skor = IoU tahmini),
    cok hucreli atama veya EMA ile egitilen bir modelde skor dagilimi
    degisir; esigi yeni modelin VALIDATION sonucundan (eval.rapor'daki
    esik taramasi) yeniden sec ve Dedektor(score_thresh=...) ile ver.

    Esik DUSUK gorunur ama dogrudur: focal loss + objectness prior 0.01
    tasarimi yuzunden model hicbir zaman yuksek guven vermez. Kusursuz
    buldugu plakalarda bile ortalama skor 0.56-0.64. Skorlar OLASILIK
    DEGIL, siralama sinyalidir; baska bir kosunun esigi buraya tasinamaz.

KAPSAM: sistem >=100 px genisligindeki plakalar icin tasarlandi (verinin
    %85'i, recall 1.000). 50-100 px calisir (recall ~0.96). <50 px mimari
    taban altinda (stride 8) ve OCR icin zaten okunamaz.

Kullanim:
    import config, infer
    d = infer.Dedektor(config.RUNS_DIR / 'v3_ana' / 'best.pt')
    sonuc = d.tahmin('foto.jpg')
    for s in sonuc:
        print(s['skor'], s['kutu_px'])
    infer.ciz('foto.jpg', sonuc)

    # OCR'a verilecek kirpim
    img = LB.load_image('foto.jpg', expect_upright=False)
    kirpim = infer.kirp(img, sonuc[0])

Komut satiri:
    python infer.py CKPT GORUNTU_VEYA_KLASOR [--skor 0.20] [--nms 0.5]
                    [--ciz CIKTI_KLASORU] [--json cikti.json]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config
import letterbox as LB
import model as M
from overfit import nms

__all__ = ["Dedektor", "kirp", "ciz", "SKOR_ESIGI", "NMS_ESIGI"]

# V3 degerlendirmesinde secildi; serbestce degistirilecek sayilar degil
# degerler config.py'de (SCORE_THRESH, NMS_THRESH, TOPK)
SKOR_ESIGI = config.SCORE_THRESH   # F2 olcutu (recall 2x agirlikli); 0.20 F1 tepesiydi
NMS_ESIGI = config.NMS_THRESH
TOPK = config.TOPK                 # NMS'e girecek aday ust siniri


class Dedektor:
    """Checkpoint'i bir kez yukler, cok sayida goruntude tekrar kullanilir.

    Her cagrida torch.load yapmak Drive uzerinde saniyeler suruyor; sinif
    olmasinin tek sebebi bu.
    """

    def __init__(self,
                 ckpt,
                 device=None,
                 score_thresh: float = SKOR_ESIGI,
                 nms_thresh: float = NMS_ESIGI,
                 canvas: int = LB.CANVAS,
                 topk: int = TOPK,
                 amp: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location=self.device, weights_only=False)
        # V3.3: parametrizasyon (sigmoid/ltrb) checkpoint'teki model_cfg'den
        self.net = M.build_from_checkpoint(ck, device=self.device)
        self.net.eval()

        self.epoch = ck.get("epoch", -1) + 1
        self.ckpt = str(ckpt)
        self.score_thresh = float(score_thresh)
        self.nms_thresh = float(nms_thresh)
        self.canvas = int(canvas)
        self.topk = int(topk)
        self.amp = bool(amp)

    # ------------------------------------------------------------ ic akis

    def _hazirla(self, img: Image.Image):
        """PIL goruntu -> (girdi tensoru, gecerlilik maskesi, meta)."""
        lb, meta = LB.letterbox(img, canvas=self.canvas)
        x = torch.from_numpy(LB.to_tensor_array(lb))
        vm = torch.from_numpy(LB.valid_mask(meta))
        return x, vm, meta

    @torch.no_grad()
    def _ileri(self, goruntuler: list[Image.Image]) -> list[list[dict]]:
        """Bir grup PIL goruntu -> her biri icin tespit listesi."""
        if not goruntuler:
            return []

        hazir = [self._hazirla(im) for im in goruntuler]
        x = torch.stack([h[0] for h in hazir]).to(self.device)
        vm = torch.stack([h[1] for h in hazir]).to(self.device)
        metalar = [h[2] for h in hazir]

        with torch.amp.autocast("cuda",
                                enabled=self.amp and self.device == "cuda"):
            raw = self.net(x)
        raw = raw.float()

        # ham cikti -> maske -> skor esigi   (decode_predictions ikisini de yapar)
        cozulmus = M.decode_predictions(raw, valid_mask=vm,
                                        score_thresh=self.score_thresh,
                                        box_param=self.net.box_param)

        sonuc = []
        for (skor, kutu), meta in zip(cozulmus, metalar):
            # top-k -> NMS
            if skor.numel() > self.topk:
                k = torch.topk(skor, self.topk).indices
                skor, kutu = skor[k], kutu[k]
            if kutu.numel():
                tut = nms(kutu, skor, self.nms_thresh)
                skor, kutu = skor[tut], kutu[tut]

            sonuc.append(self._paketle(skor, kutu, meta))
        return sonuc

    def _paketle(self, skor: torch.Tensor, kutu: torch.Tensor,
                 meta: LB.LetterboxMeta) -> list[dict]:
        """Tuval koordinatindaki tespitleri orijinal koordinata cevirip paketler."""
        s = skor.detach().cpu().numpy()
        k_tuval = kutu.detach().cpu().numpy().reshape(-1, 4)
        if len(s) == 0:
            return []

        k_orij = LB.unletterbox_boxes(k_tuval, meta)              # normalize, orijinal
        k_piks = LB.boxes_to_pixels(k_orij, meta.orig_w, meta.orig_h)

        sira = np.argsort(-s)                                     # skora gore azalan
        cikti = []
        for i in sira:
            cikti.append({
                "skor": float(s[i]),
                "kutu_norm": k_orij[i].tolist(),                  # [xc,yc,w,h] orijinale gore
                "kutu_px": k_piks[i].tolist(),                    # [x0,y0,x1,y1] orijinal piksel
                "kutu_tuval": k_tuval[i].tolist(),                # [xc,yc,w,h] 960 tuvale gore
                "genislik_px": float(k_piks[i][2] - k_piks[i][0]),
                "genislik_tuval": float(k_tuval[i][2] * meta.canvas),
            })
        return cikti

    # ------------------------------------------------------------ genel API

    def tahmin(self, kaynak) -> list[dict]:
        """Tek goruntu: dosya yolu veya PIL.Image -> tespit listesi.

        Dosya yolundan okunurken expect_upright=False kullanilir: cikarimda
        gelen fotograf telefondan ham gelebilir, EXIF orientation etiketi
        varsa uygulanmalidir. (Egitim yolunda tam tersi; orada etiket
        bulunmasi yanlis klasorden okundugunun isaretidir.)
        """
        img = (kaynak if isinstance(kaynak, Image.Image)
               else LB.load_image(kaynak, expect_upright=False))
        return self._ileri([img])[0]

    def toplu(self, yollar, batch_size: int = 8) -> dict:
        """Cok sayida dosya -> {yol: tespit listesi}."""
        yollar = [str(y) for y in yollar]
        cikti = {}
        for i in range(0, len(yollar), batch_size):
            parca = yollar[i:i + batch_size]
            imgs = [LB.load_image(y, expect_upright=False) for y in parca]
            for y, s in zip(parca, self._ileri(imgs)):
                cikti[y] = s
        return cikti

    def klasor(self, dizin, desenler=("*.jpg", "*.jpeg", "*.png"),
               batch_size: int = 8) -> dict:
        d = Path(dizin)
        yollar = sorted({p for desen in desenler for p in d.glob(desen)})
        return self.toplu(yollar, batch_size=batch_size)


# ---------------------------------------------------------------- yardimcilar

def kirp(img, tespit: dict, pad: float = config.CROP_PAD) -> Image.Image:
    """Tespit edilen plakayi orijinal fotograftan kirpar. OCR'a giden sey bu.

    pad : kutunun her yanina eklenen pay, kutu genisliginin orani olarak.
          0.10 varsayilan, cunku olculen ortalama IoU 0.915 -> kutu gercekten
          birkac piksel sapabiliyor; pay o sapmayi yutar. Pay olmadan
          karakterlerin kenari kesilebilir.

    Kutu fotograf disina tasarsa kirpilir (model tasan kutu uretebilir;
    egitimde bilerek kirpmiyoruz, burada kirpmak zorundayiz).
    """
    if isinstance(img, (str, Path)):
        img = LB.load_image(img, expect_upright=False)
    x0, y0, x1, y1 = tespit["kutu_px"]
    px = (x1 - x0) * pad
    py = (y1 - y0) * pad
    x0 = max(0, int(round(x0 - px)))
    y0 = max(0, int(round(y0 - py)))
    x1 = min(img.width, int(round(x1 + px)))
    y1 = min(img.height, int(round(y1 + py)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"gecersiz kirpim: {(x0, y0, x1, y1)}")
    return img.crop((x0, y0, x1, y1))


def ciz(kaynak, tespitler: list[dict], yol=None, baslik: str | None = None):
    """Tespitleri orijinal fotograf uzerine cizer."""
    import matplotlib
    if yol is not None:
        matplotlib.use("Agg")
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt

    img = (kaynak if isinstance(kaynak, Image.Image)
           else LB.load_image(kaynak, expect_upright=False))

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.imshow(img)
    ax.axis("off")
    for t in tespitler:
        x0, y0, x1, y1 = t["kutu_px"]
        ax.add_patch(mp.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                  fill=False, lw=2.0, edgecolor="lime"))
        ax.text(x0, max(0, y0 - 6), f"{t['skor']:.2f}", color="lime",
                fontsize=11, weight="bold")
    ax.set_title(baslik or f"{len(tespitler)} plaka")
    plt.tight_layout()
    if yol is not None:
        plt.savefig(yol, dpi=120, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
    return fig


# ---------------------------------------------------------------- komut satiri

def _cli():
    import argparse
    import json
    ap = argparse.ArgumentParser(description="V3 plaka tespiti")
    ap.add_argument("ckpt")
    ap.add_argument("kaynak", help="goruntu dosyasi veya klasor")
    ap.add_argument("--skor", type=float, default=SKOR_ESIGI)
    ap.add_argument("--nms", type=float, default=NMS_ESIGI)
    ap.add_argument("--ciz", default=None, help="cizimlerin yazilacagi klasor")
    ap.add_argument("--json", default=None, help="sonuclarin yazilacagi json")
    a = ap.parse_args()

    d = Dedektor(a.ckpt, score_thresh=a.skor, nms_thresh=a.nms)
    print(f"checkpoint epoch {d.epoch} | cihaz {d.device} | "
          f"skor {d.score_thresh} | NMS {d.nms_thresh}")

    kaynak = Path(a.kaynak)
    sonuc = d.klasor(kaynak) if kaynak.is_dir() else {str(kaynak): d.tahmin(kaynak)}

    toplam = 0
    for yol, ts in sonuc.items():
        toplam += len(ts)
        skorlar = ", ".join(f"{t['skor']:.2f}" for t in ts) or "-"
        print(f"{Path(yol).name:>40}  {len(ts)} plaka  [{skorlar}]")
        if a.ciz:
            cikti = Path(a.ciz)
            cikti.mkdir(parents=True, exist_ok=True)
            ciz(yol, ts, yol=cikti / f"{Path(yol).stem}_tespit.jpg")

    print(f"\n{len(sonuc)} goruntu, {toplam} plaka")
    if a.json:
        Path(a.json).write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))
        print(f"json -> {a.json}")


# ---------------------------------------------------------------- testler

def _gecici_model(tmp):
    """Egitilmemis modeli checkpoint olarak kaydeder (testler icin)."""
    net = M.build_model(device="cpu")
    yol = tmp / "sahte.pt"
    torch.save({"model": net.state_dict(), "epoch": 0}, yol)
    return yol


def _test_ters_donusum():
    """Cikarim zincirinin ters yonu: orijinal -> tuval -> orijinal, kayipsiz mi.

    Bu testin yeri burasi, cunku infer.py'nin tek gercek isi bu donusum.
    Yanlissa kutular sessizce kayar; model dogru calisirken sonuc bozulur.
    """
    img = Image.new("RGB", (1280, 720), (90, 90, 90))
    _, meta = LB.letterbox(img)

    kutular = np.array([[0.5, 0.5, 0.16, 0.034],
                        [0.12, 0.88, 0.40, 0.085],
                        [0.90, 0.10, 0.05, 0.011]], np.float32)
    tuval = LB.letterbox_boxes(kutular, meta)
    geri = LB.unletterbox_boxes(tuval, meta)
    hata = float(np.abs(geri - kutular).max())
    assert hata < 1e-5, hata

    piks = LB.boxes_to_pixels(geri, meta.orig_w, meta.orig_h)
    # ilk kutu: merkez (640, 360), genislik 0.16*1280 = 204.8
    assert abs((piks[0, 0] + piks[0, 2]) / 2 - 640) < 0.1, piks[0]
    assert abs((piks[0, 2] - piks[0, 0]) - 204.8) < 0.1, piks[0]
    print(f"  orijinal -> tuval -> orijinal  en buyuk hata {hata:.2e}")


def _test_akis(tmp):
    """Uctan uca calisiyor mu, cikti sozlugu beklenen anahtarlari tasiyor mu."""
    ckpt = _gecici_model(tmp)
    img_yol = tmp / "a.jpg"
    Image.new("RGB", (1600, 900), (60, 80, 100)).save(img_yol)

    d = Dedektor(ckpt, device="cpu", score_thresh=0.001, amp=False)
    ts = d.tahmin(img_yol)
    assert isinstance(ts, list)
    if ts:
        t = ts[0]
        for anahtar in ("skor", "kutu_norm", "kutu_px", "kutu_tuval",
                        "genislik_px", "genislik_tuval"):
            assert anahtar in t, anahtar
        # skora gore azalan sirali
        skorlar = [x["skor"] for x in ts]
        assert skorlar == sorted(skorlar, reverse=True)
    print(f"  egitilmemis model, esik 0.001: {len(ts)} tespit, alanlar tamam")


def _test_esik_ve_bos(tmp):
    """Yuksek esikte bos liste donmeli, patlamamali."""
    ckpt = _gecici_model(tmp)
    img_yol = tmp / "b.jpg"
    Image.new("RGB", (800, 800), (20, 20, 20)).save(img_yol)

    d = Dedektor(ckpt, device="cpu", score_thresh=0.999, amp=False)
    ts = d.tahmin(img_yol)
    assert ts == [], ts
    print("  esik 0.999 -> bos liste, hata yok")


def _test_toplu_tek_ayni(tmp):
    """Toplu islem tek tek islemle ayni sonucu vermeli.

    Batch'te farkli en-boy oranlarindaki goruntuler bir arada; her birinin
    meta'si farkli. Eslesme bozulursa kutular baska fotografin olceginde
    cikar ve bu sessizce olur.
    """
    ckpt = _gecici_model(tmp)
    yollar = []
    for i, (w, h) in enumerate([(1280, 720), (720, 1280), (900, 900)]):
        y = tmp / f"c{i}.jpg"
        Image.new("RGB", (w, h), (30 + 50 * i, 70, 110)).save(y)
        yollar.append(y)

    d = Dedektor(ckpt, device="cpu", score_thresh=0.001, amp=False)
    toplu = d.toplu(yollar, batch_size=3)
    for y in yollar:
        tek = d.tahmin(y)
        t = toplu[str(y)]
        assert len(tek) == len(t), (len(tek), len(t))
        for a, b in zip(tek, t):
            assert abs(a["skor"] - b["skor"]) < 1e-6
            assert np.allclose(a["kutu_px"], b["kutu_px"], atol=1e-4)
    print(f"  3 farkli en-boy orani, toplu == tek tek ({len(toplu)} goruntu)")


def _test_kirpim(tmp):
    """Kirpim fotograf sinirlari icinde kalmali, pay uygulanmali."""
    img = Image.new("RGB", (1000, 600), (120, 120, 120))
    # kenara dayanmis kutu: pay disari tasirdi, kirpilmali
    t = {"kutu_px": [2.0, 1.0, 102.0, 22.0]}
    k = kirp(img, t, pad=0.10)
    assert k.width <= 1000 and k.height <= 600
    assert k.size[0] > 0 and k.size[1] > 0
    # ortadaki kutu: pay tam uygulanmali (100 genislik -> +10 her yan)
    t2 = {"kutu_px": [400.0, 300.0, 500.0, 321.0]}
    k2 = kirp(img, t2, pad=0.10)
    assert k2.width == 120, k2.width
    assert k2.height == 25, k2.height          # 21 * 1.2 = 25.2 -> yuvarlama
    print(f"  kirpim: kenarda {k.size}, ortada {k2.size} (pay %10)")


def _test_sira_valid_mask(tmp):
    """valid_mask gercekten uygulaniyor mu: dolgu bolgesinde tespit olmamali.

    Dikey bir goruntude sol ve sag dolgu var. Tespitlerin tuval x koordinati
    gercek goruntu dikdortgeni icinde kalmali.
    """
    ckpt = _gecici_model(tmp)
    y = tmp / "d.jpg"
    Image.new("RGB", (600, 1200), (45, 65, 85)).save(y)     # dar ve uzun

    d = Dedektor(ckpt, device="cpu", score_thresh=0.001, amp=False)
    img = LB.load_image(y, expect_upright=False)
    _, meta = LB.letterbox(img)
    assert meta.left > 0, meta                               # dolgu gercekten var

    ts = d.tahmin(y)
    sol = meta.left / meta.canvas
    sag = (meta.left + meta.new_w) / meta.canvas
    for t in ts:
        xc = t["kutu_tuval"][0]
        assert sol - 1e-6 <= xc <= sag + 1e-6, (xc, sol, sag)
    print(f"  dolgu {meta.left} px; {len(ts)} tespitin hepsi gercek bolgede")


def _smoke():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        print("\n[1] Ters donusum")
        _test_ters_donusum()
        print("\n[2] Uctan uca akis")
        _test_akis(tmp)
        print("\n[3] Esik ve bos sonuc")
        _test_esik_ve_bos(tmp)
        print("\n[4] Toplu == tek tek")
        _test_toplu_tek_ayni(tmp)
        print("\n[5] Kirpim")
        _test_kirpim(tmp)
        print("\n[6] valid_mask etkisi")
        _test_sira_valid_mask(tmp)
    print("\nTUM KONTROLLER GECTI\n")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _cli()
    else:
        _smoke()
