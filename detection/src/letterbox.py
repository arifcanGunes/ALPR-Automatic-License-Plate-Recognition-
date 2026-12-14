"""
letterbox.py - Plaka Tespit Sistemi V3

Fotografi modelin bekledigi 960x960 tuvale, en-boy oranini bozmadan oturtur.
Kutulari ayni donusumden gecirir, dolgu bolgesini isaretleyen gecerlilik
maskesini uretir ve cikarimda kutulari orijinal fotografa geri cevirmek icin
gereken metadata'yi saklar.

Tasarim kararlari (V3 karar kaydi, bolum 2 ve 3):
  - PIL, RGB, 960x960 tuval, LANCZOS, scaleup=True
  - Dolgu RGB(114,114,114), ortalanmis, tamsayi bolmesiyle
  - Olcek ve padding ters donusum icin saklanir
  - Hucre merkezi gercek goruntu dikdortgeni icindeyse hucre gecerli
  - Pozitif hucreler her kosulda gecerli sayilir
  - Ayni kurallar train / val / test / cikarim icin birebir ayni

Bagimliliklar: numpy, Pillow. Torch'a bagli degildir; Dataset tensore cevirir.

Koordinat sistemleri
--------------------
  "orijinal" : kutular orijinal fotografa gore normalize (YOLO TXT'teki hali)
  "tuval"    : kutular 960x960 tuvale gore normalize (modelin gordugu dunya)
Model yalnizca tuval dunyasini gorur. Cikarimda cevabi orijinal dunyaya
geri cevirmek icin unletterbox_boxes kullanilir.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

__all__ = [
    "CANVAS", "STRIDE", "GRID", "PAD_VALUE",
    "LetterboxMeta",
    "load_image", "read_yolo_labels",
    "letterbox", "to_tensor_array",
    "letterbox_boxes", "unletterbox_boxes", "boxes_to_pixels",
    "grid_cells", "valid_mask", "find_cell_collisions", "box_overflow_px",
    "prepare", "meta_for_size", "image_size", "assign_cells", "inner_mask",
    "ASSIGN_MODES",
]

ASSIGN_MODES = ("single", "center")

# --------------------------------------------------------------------- sabitler

CANVAS = 960          # tuval kenari
STRIDE = 8            # ilk alti conv'un toplam stride'i (2 x 2 x 2)
GRID = CANVAS // STRIDE   # 120
PAD_VALUE = 114       # notr gri; artirmadaki bosluklar da ayni degerle doldurulur

EXIF_ORIENTATION_TAG = 0x0112

# dx/dy tanim geregi [0,1) araliginda olmali. Bozuk bir etikette xc tam 1.0
# olursa dx 1.0 cikar ve sigmoid onu uretemez; ust siniri bu kadar kirpiyoruz.
_OFFSET_MAX = 1.0 - 1e-6


# ----------------------------------------------------------------------- meta

@dataclass(frozen=True)
class LetterboxMeta:
    """Bir fotografa ozgu donusum bilgisi.

    Ters donusum icin gereken dort sayi: new_w, new_h, left, top.
    orig_w / orig_h normalize koordinati piksele cevirmek icin tutulur.
    Her fotografta farklidir; bu yuzden tek bir sabit ters formul yoktur.
    """
    orig_w: int
    orig_h: int
    new_w: int          # yuvarlanmis olcekli genislik
    new_h: int          # yuvarlanmis olcekli yukseklik
    left: int           # sol dolgu = gercek goruntunun tuvaldeki x baslangici
    top: int            # ust dolgu = gercek goruntunun tuvaldeki y baslangici
    canvas: int = CANVAS

    # -- gercek uygulanan olcek. r DEGIL: yuvarlama sonrasi gercek oran.
    @property
    def scale_x(self) -> float:
        return self.new_w / self.orig_w

    @property
    def scale_y(self) -> float:
        return self.new_h / self.orig_h

    @property
    def right(self) -> int:
        return self.canvas - self.new_w - self.left

    @property
    def bottom(self) -> int:
        return self.canvas - self.new_h - self.top

    @property
    def image_rect(self) -> tuple[int, int, int, int]:
        """Gercek goruntunun tuvaldeki dikdortgeni: (x0, y0, x1, y1); x1/y1 haric."""
        return (self.left, self.top,
                self.left + self.new_w, self.top + self.new_h)

    def as_dict(self) -> dict:
        """DataLoader'in default_collate'i dataclass'i birlestiremez; dict verir."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LetterboxMeta":
        """Collate sonrasi tek bir ornegi geri kurmak icin."""
        return cls(**{k: int(v) for k, v in d.items()})


# ---------------------------------------------------------------- goruntu okuma

def load_image(path, expect_upright: bool = True) -> Image.Image:
    """Fotografi RGB olarak acar.

    expect_upright=True  : hazirlik adimindan gecmis dosyalar icin (splits/*).
        EXIF orientation etiketi bulursa SESSIZCE duzeltmez, hata verir.
        Cunku o dosyalarda etiket bulunmasi bir yon sorunu degil, yanlis
        klasorden (ornegin data/original) okuma sorunudur.

    expect_upright=False : cikarimda, telefondan gelen ham fotograf icin.
        Etiket varsa uygular.

    Not: veri hazirligindaki 7. adimda 388 fotograf kalici olarak dondurulmus
    ve etiket atilmisti; dogrulama taramasinda 1897 dosyanin tamaminda
    orientation=1 cikti. Yani egitim yolunda bu fonksiyon hicbir sey yapmaz.
    """
    img = Image.open(path)
    orientation = img.getexif().get(EXIF_ORIENTATION_TAG, 1)

    if orientation != 1:
        if expect_upright:
            raise ValueError(
                f"{path}: EXIF orientation={orientation}. Bu dosya hazirlik "
                f"adimindan gecmemis olabilir (data/original?). "
                f"Cikarimda okuyorsan expect_upright=False kullan."
            )
        img = ImageOps.exif_transpose(img)

    return img.convert("RGB")


def read_yolo_labels(path) -> np.ndarray:
    """YOLO TXT -> (N,4) float32 [xc, yc, w, h], orijinale gore normalize.

    class_id okunur ama atilir (tek sinif: plate=0).
    Bos veya olmayan dosya -> (0,4) dizi; nesnesiz goruntu gecerli bir
    negatif ornektir, hata degildir.
    """
    path = Path(path)
    if not path.exists():
        return np.zeros((0, 4), dtype=np.float32)

    rows = []
    for ln, line in enumerate(path.read_text().splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path}:{ln}: 5 alan bekleniyordu, {len(parts)} geldi")
        rows.append([float(v) for v in parts[1:]])

    if not rows:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


# ------------------------------------------------------------------- letterbox

def letterbox(img: Image.Image,
              canvas: int = CANVAS,
              scaleup: bool = True,
              resample=Image.LANCZOS,
              pad_value: int = PAD_VALUE) -> tuple[Image.Image, LetterboxMeta]:
    """Oran korunarak olcekler, gri tuvale ortalar.

    Adimlar:
      1) r = min(canvas/w0, canvas/h0)  -> min, cunku goruntu tuvale SIGMALI.
                                           max alinsaydi tasan kisim kesilirdi.
      2) new_w/new_h = round(...)       -> piksel tamsayi olmak zorunda. round,
                                           floor gibi sistematik kucultme yapmaz.
      3) dolgu = canvas - new           -> tek sayi olabilir; o zaman asimetrik
                                           bolunur (ornegin 121 / 122).
      4) left/top = dolgu // 2          -> dolgu/2 DEGIL. Goruntu gercekten
                                           tamsayi pikselden basliyor.
      5) paste                          -> gercek goruntu artik
                                           [left, left+new_w) x [top, top+new_h)

    Doner: (tuval goruntusu, meta)
    """
    w0, h0 = img.size
    meta = meta_for_size(w0, h0, canvas=canvas, scaleup=scaleup)

    if (meta.new_w, meta.new_h) != (w0, h0):
        img = img.resize((meta.new_w, meta.new_h), resample)

    out = Image.new("RGB", (canvas, canvas), (pad_value, pad_value, pad_value))
    out.paste(img, (meta.left, meta.top))
    return out, meta


def meta_for_size(w0: int, h0: int, canvas: int = CANVAS,
                  scaleup: bool = True) -> LetterboxMeta:
    """letterbox() ile BIREBIR ayni meta'yi, goruntuyu cozmeden uretir.

    letterbox() da bunu cagirir; yani iki yol tanim geregi ayni sonucu verir.
    Kullanim: kutu istatistikleri (train_box_bias) icin 2500 JPEG'i cozup
    LANCZOS'la kucultmek gereksiz -- yalnizca boyut lazim.
    """
    if w0 <= 0 or h0 <= 0:
        raise ValueError(f"Gecersiz goruntu boyutu: {w0}x{h0}")

    r = min(canvas / w0, canvas / h0)
    if not scaleup:
        r = min(r, 1.0)

    # Uzun kenar tanim geregi tam canvas'a oturur; kisa kenarda yuvarlama olur.
    new_w = min(canvas, max(1, round(w0 * r)))
    new_h = min(canvas, max(1, round(h0 * r)))

    dw, dh = canvas - new_w, canvas - new_h
    left, top = dw // 2, dh // 2          # kalan fazlalik saga / asagi gider
    return LetterboxMeta(orig_w=w0, orig_h=h0, new_w=new_w, new_h=new_h,
                         left=left, top=top, canvas=canvas)


def image_size(path, expect_upright: bool = True) -> tuple[int, int]:
    """Goruntu boyutunu YALNIZ basliktan okur (piksel cozulmez).

    load_image ile ayni EXIF kurali: expect_upright=True iken orientation
    etiketi bulunursa hata verir; False iken donmus boyutu dondurur.
    """
    with Image.open(path) as img:
        w, h = img.size
        orientation = img.getexif().get(EXIF_ORIENTATION_TAG, 1)
    if orientation != 1:
        if expect_upright:
            raise ValueError(f"{path}: EXIF orientation={orientation}.")
        if orientation in (5, 6, 7, 8):          # 90/270 derece: kenarlar yer degistirir
            w, h = h, w
    return w, h


def to_tensor_array(img: Image.Image) -> np.ndarray:
    """PIL RGB -> float32, [0,1], CHW numpy dizisi.

    V3 baslangicinda ek kanal mean/std standardizasyonu YOK; dolgu degeri
    114/255 = 0.447 olarak dogrudan aga girer.
    """
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"RGB bekleniyordu, sekil {arr.shape}")
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


# ------------------------------------------------------------ kutu donusumleri

def letterbox_boxes(boxes, meta: LetterboxMeta) -> np.ndarray:
    """Orijinale gore normalize kutular -> tuvale gore normalize kutular.

    Dort adimlik zincir (yc ornegi):
        1) normalize -> orijinal piksel :  yc * orig_h
        2) olcekle                      :  * (new_h / orig_h)
        3) dolgu kadar kaydir           :  + top
        4) tuvale gore normalize        :  / canvas
    1 ve 2 birlesince orig_h sadelesir, geriye yc * new_h kalir.

    Bu yuzden r DEGIL new_h kullaniyoruz: goruntu gercekten new_h piksel
    yuksekliginde. r ile carpsaydik alt kenardaki bir kutu, yapistirilan
    goruntunun disina yuvarlama farki kadar tasardi.

    boxes: (N,4) [xc, yc, w, h]
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    c = float(meta.canvas)
    xc = (b[:, 0] * meta.new_w + meta.left) / c
    yc = (b[:, 1] * meta.new_h + meta.top) / c
    w = b[:, 2] * meta.new_w / c
    h = b[:, 3] * meta.new_h / c
    return np.stack([xc, yc, w, h], axis=1).astype(np.float32)


def unletterbox_boxes(boxes, meta: LetterboxMeta) -> np.ndarray:
    """Tuvale gore normalize kutular -> orijinale gore normalize kutular.

    letterbox_boxes'in tam tersi. Cikarimda zorunludur: model yalnizca
    960x960 tuvali gordugu icin cevabini tuval koordinatinda verir, ama
    kutuyu gercek fotografa cizmek veya oradan kirpmak isteriz.

    Atlanirsa kutu hem dolgu kadar kayar hem de olcek kadar kisa kalir.
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    c = float(meta.canvas)
    xc = (b[:, 0] * c - meta.left) / meta.new_w
    yc = (b[:, 1] * c - meta.top) / meta.new_h
    w = b[:, 2] * c / meta.new_w
    h = b[:, 3] * c / meta.new_h
    return np.stack([xc, yc, w, h], axis=1).astype(np.float32)


def boxes_to_pixels(boxes, width: int, height: int) -> np.ndarray:
    """Normalize [xc,yc,w,h] -> piksel kose kutusu (N,4) [x_min,y_min,x_max,y_max].

    Gorsel kontrol ve OCR kirpmasi icin. width/height hangi dunyadaysan onun
    boyutlari: tuval icin (960,960), orijinal icin (orig_w, orig_h), tam
    cozunurluklu kaynak icin onun boyutlari.
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    x, y = b[:, 0] * width, b[:, 1] * height
    hw, hh = b[:, 2] * width / 2.0, b[:, 3] * height / 2.0
    return np.stack([x - hw, y - hh, x + hw, y + hh], axis=1).astype(np.float32)


def box_overflow_px(boxes_canvas, meta: LetterboxMeta) -> float:
    """Kutularin gercek goruntu dikdortgeninden ne kadar tastigini piksel olarak
    doner. Negatif deger "hepsi iceride, en yakin kenara bu kadar mesafe var"
    demektir. Artirmasiz veride negatif cikmali.

    Teshis amaclidir; kirpma YAPMAZ. Egitimde kutuyu erken kirpmak gercek bir
    hatayi maskeler ve CIoU gradyanini bozar.
    """
    b = np.asarray(boxes_canvas, dtype=np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        return float("-inf")

    c = float(meta.canvas)
    x0, y0, x1, y1 = meta.image_rect
    x_min = (b[:, 0] - b[:, 2] / 2) * c
    x_max = (b[:, 0] + b[:, 2] / 2) * c
    y_min = (b[:, 1] - b[:, 3] / 2) * c
    y_max = (b[:, 1] + b[:, 3] / 2) * c
    return float(max(x0 - x_min.min(), x_max.max() - x1,
                     y0 - y_min.min(), y_max.max() - y1))


# --------------------------------------------------------------- grid atamasi

def grid_cells(boxes_canvas, grid: int = GRID):
    """Tuval kutulari -> (rows, cols, dx, dy).

    Her gercek kutunun MERKEZINI iceren TEK hucre pozitiftir (V3). Komsu 3x3
    atama yoktur: komsu hucre icin gereken ofset [0,1) disina cikar ve sigmoid
    onu uretemez.

    rows/cols [0, grid-1] araligina kirpilir. Etiket merkezi tam kenarda
    (xc == 1.0) olursa kirpma olmadan IndexError alinir. Mevcut veride boyle
    bir etiket yok, ama artirma acildiginda kaydirma bunu uretebilir.
    """
    b = np.asarray(boxes_canvas, dtype=np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        empty_i = np.zeros((0,), dtype=np.int64)
        empty_f = np.zeros((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f

    fx, fy = b[:, 0] * grid, b[:, 1] * grid
    cols = np.clip(np.floor(fx), 0, grid - 1).astype(np.int64)
    rows = np.clip(np.floor(fy), 0, grid - 1).astype(np.int64)

    dx = np.clip(fx - cols, 0.0, _OFFSET_MAX).astype(np.float32)
    dy = np.clip(fy - rows, 0.0, _OFFSET_MAX).astype(np.float32)
    return rows, cols, dx, dy


def find_cell_collisions(rows, cols):
    """Ayni hucreye dusen kutu gruplarini doner: [(row, col, [indeks, ...]), ...].

    Hucre 8 piksel; iki plakanin merkezi 8 pikselden yakinsa ayni hucreye duser
    ve hucre basina tek kutu saklandigi icin biri kaybolur.
    V3 karari: sessizce kucuk kutuyu secme, once uyar ve ornegi kaydet.
    """
    rows = np.asarray(rows).reshape(-1)
    cols = np.asarray(cols).reshape(-1)
    seen: dict[tuple[int, int], list[int]] = {}
    for i, (r, c) in enumerate(zip(rows.tolist(), cols.tolist())):
        seen.setdefault((r, c), []).append(i)
    return [(r, c, idx) for (r, c), idx in seen.items() if len(idx) > 1]


def assign_cells(boxes_canvas, grid: int = GRID, mode: str = "single",
                 radius: float = 0.5,
                 max_radius_cells: tuple[float, float] | None = (5.0, 2.0)):
    """Tuval kutulari -> pozitif hucreler (V3.3).

    mode="single" : her kutunun MERKEZINI iceren tek hucre (V3 davranisi).
    mode="center" : kutuya ORANLI merkez bolgesi. Hucre merkezi (c+0.5)/G,
                    kutu merkezine yatayda radius*w/2, dikeyde radius*h/2
                    mesafedeyse pozitif. Merkez hucresi HER ZAMAN aday.
                    Plaka yatay (oran ~4.7) oldugu icin pozitifler yatayda
                    yayilir, dikeyde plakanin disina tasmaz. Sabit 3x3
                    kucuk plakalarda ust/alt hucreleri plakanin disina atardi.
                    max_radius_cells (x, y): yaricapin HUCRE cinsinden ust
                    siniri. Olculen: sinirsiz radius=0.5 ile train'de kutu
                    basina ortalama 26, en fazla 528 hucre -- loss pozitif
                    hucre sayisina bolundugu icin buyuk plakalar egitime
                    hakim olurdu. (5, 2) = yatayda +-40, dikeyde +-16 px;
                    medyan plaka (149x34 px) sinira takilmaz.

    Ayni hucre birden fazla kutunun adayiysa:
      1) o hucre birinin MERKEZ hucresiyse o kazanir
      2) single: buyuk kutu kazanir (V3'teki keep_larger ile ayni)
         center: kucuk kutu kazanir (FCOS sozlesmesi; buyuk kutunun baska
                 hucresi zaten vardir)

    Doner: (rows, cols, obj, kayip)
      rows, cols : (K,) int64 pozitif hucreler
      obj        : (K,) int64 her hucrenin ait oldugu kutu indeksi
      kayip      : hic hucre alamayan kutularin indeks listesi (cakisma)
    """
    if mode not in ASSIGN_MODES:
        raise ValueError(f"mode: {mode!r}, beklenen {ASSIGN_MODES}")
    b = np.asarray(boxes_canvas, dtype=np.float64).reshape(-1, 4)
    bos = np.zeros((0,), dtype=np.int64)
    if b.shape[0] == 0:
        return bos, bos, bos, []

    alan = b[:, 2] * b[:, 3]
    merkez_r = np.clip(np.floor(b[:, 1] * grid), 0, grid - 1).astype(np.int64)
    merkez_c = np.clip(np.floor(b[:, 0] * grid), 0, grid - 1).astype(np.int64)

    # (hucre) -> en iyi (oncelik anahtari, kutu)
    en_iyi: dict[tuple[int, int], tuple[tuple, int]] = {}

    def aday(r, c, i, merkez):
        boyut = -alan[i] if mode == "single" else alan[i]
        anahtar = (0 if merkez else 1, boyut, i)        # kucuk anahtar kazanir
        k = (int(r), int(c))
        if k not in en_iyi or anahtar < en_iyi[k][0]:
            en_iyi[k] = (anahtar, i)

    for i in range(b.shape[0]):
        if mode == "single":
            aday(merkez_r[i], merkez_c[i], i, True)
            continue
        xc, yc, w, h = b[i]
        # ltrb'de tahmin edilen kutu hucrenin merkez noktasini (anchor)
        # ICERMEK zorunda (softplus > 0). Cok basik kutularda (< 8 px)
        # merkez hucresinin anchor'u kutunun disinda kalabilir; o zaman o
        # hucreden ulasilabilen en iyi IoU 4 px'lik kutuda ~0.71. Kutunun
        # icinde anchor'u olan baska aday varsa merkez hucresi atlanir.
        mx, my = (merkez_c[i] + 0.5) / grid, (merkez_r[i] + 0.5) / grid
        merkez_icte = abs(mx - xc) <= w / 2 and abs(my - yc) <= h / 2
        rx, ry = radius * w / 2, radius * h / 2
        if max_radius_cells is not None:
            rx = min(rx, max_radius_cells[0] / grid)
            ry = min(ry, max_radius_cells[1] / grid)
        c0 = max(0, int(np.floor((xc - rx) * grid - 0.5)))
        c1 = min(grid - 1, int(np.ceil((xc + rx) * grid - 0.5)))
        r0 = max(0, int(np.floor((yc - ry) * grid - 0.5)))
        r1 = min(grid - 1, int(np.ceil((yc + ry) * grid - 0.5)))
        for r in range(r0, r1 + 1):
            ay = (r + 0.5) / grid
            if abs(ay - yc) > ry:
                continue
            for c in range(c0, c1 + 1):
                ax = (c + 0.5) / grid
                if abs(ax - xc) <= rx:
                    aday(r, c, i, (r == merkez_r[i] and c == merkez_c[i]))
        bolgede_var = any(v[1] == i for v in en_iyi.values())
        if merkez_icte or not bolgede_var:
            aday(merkez_r[i], merkez_c[i], i, True)

    if not en_iyi:
        return bos, bos, bos, list(range(b.shape[0]))
    hucreler = sorted(en_iyi.items())
    rows = np.array([k[0] for k, _ in hucreler], dtype=np.int64)
    cols = np.array([k[1] for k, _ in hucreler], dtype=np.int64)
    obj = np.array([v[1] for _, v in hucreler], dtype=np.int64)
    kayip = sorted(set(range(b.shape[0])) - set(obj.tolist()))
    return rows, cols, obj, kayip


def inner_mask(boxes_canvas, grid: int = GRID) -> np.ndarray:
    """(grid, grid) bool: hucre MERKEZI herhangi bir kutunun icinde mi.

    Cok hucreli atamada kutunun icinde olup pozitif SECILMEYEN hucreler
    (plakanin uclari) objectness loss'undan cikarilabilir ("ignore"):
    plakanin uzerindeki bir hucreye "burada plaka yok" demek celiskili
    bir sinyal olur. Cikarimi etkilemez; yalniz loss'ta kullanilir.
    """
    m = np.zeros((grid, grid), dtype=bool)
    b = np.asarray(boxes_canvas, dtype=np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        return m
    centers = (np.arange(grid, dtype=np.float64) + 0.5) / grid
    for xc, yc, w, h in b:
        vx = np.abs(centers - xc) <= w / 2
        vy = np.abs(centers - yc) <= h / 2
        m |= vy[:, None] & vx[None, :]
    return m


# ----------------------------------------------------------- gecerlilik maskesi

def valid_mask(meta: LetterboxMeta,
               rows=None,
               cols=None,
               grid: int = GRID,
               stride: int = STRIDE) -> np.ndarray:
    """(grid, grid) bool maske. [satir, sutun] = [y, x].

    Kural: hucrenin MERKEZ NOKTASI gercek goruntu dikdortgeni icindeyse hucre
    gecerli. Satir i'nin merkezi (i + 0.5) * stride pikselde.

    Merkez noktasi kurali, hedef olustururken kutu merkezinin dustugu hucreye
    bakmakla ayni mantik. Farkli kurallar (ornegin "kesisiyorsa gecerli") kenar
    durumlarinda bu iki yerin celismesine yol acar.

    rows/cols verilirse o hucreler kosulsuz gecerli yapilir. Buna gerek duyulan
    durum: top'un 8'e bolumunden kalan 5, 6 veya 7 ise, gercek bolgenin ilk
    birkac pikselindeki bir kutu, merkezi dolguda kalan bir hucreye dusebilir.
    Ornek: top=213 (213 mod 8 = 5), kutu merkezi y=213.5 -> satir 26, hucre
    merkezi 212 < 213. Nadir ama bedavaya sigorta.

    Dolgu hucreleri objectness kaybindan bu maskeyle cikarilir ve CIKARIMDA da
    ayni maske uygulanir. Cikarim sirasi: ham cikti -> maske -> skor esigi ->
    NMS. Maske NMS'ten sonra uygulanirsa, dolguda cikan yuksek skorlu bir
    tahmin gercek bir plakayi NMS'te bastirabilir.
    """
    centers = (np.arange(grid, dtype=np.float64) + 0.5) * stride
    x0, y0, x1, y1 = meta.image_rect
    vx = (centers >= x0) & (centers < x1)
    vy = (centers >= y0) & (centers < y1)
    mask = vy[:, None] & vx[None, :]

    if rows is not None and cols is not None:
        rows = np.asarray(rows).reshape(-1)
        cols = np.asarray(cols).reshape(-1)
        if rows.size:
            mask = mask.copy()
            mask[rows, cols] = True
    return mask


# ------------------------------------------------------------------ tek cagri

def prepare(path,
            boxes_norm=None,
            canvas: int = CANVAS,
            scaleup: bool = True,
            expect_upright: bool = True) -> dict:
    """Dataset.__getitem__ icin tek giris noktasi.

    Doner: dict
        image      (3, canvas, canvas) float32 [0,1]
        boxes      (N,4) float32, TUVALE gore normalize
        rows, cols (N,)  int64   pozitif hucre indeksleri
        dx, dy     (N,)  float32 hucre ici ofsetler, [0,1)
        valid_mask (grid, grid) bool
        meta       LetterboxMeta

    boxes_norm verilmezse ayni koktan labels/<stem>.txt okunur
    (.../images/x.jpg -> .../labels/x.txt).

    Hedef tensorunu (5, grid, grid) kurmak Dataset'in isidir; burada yalniz
    gerekli bilesenler uretilir.

    Not: egitim yolu (dataset.PlateDataset) bu fonksiyonu kullanmaz. Orada
    artirma letterbox'tan SONRA, 960 sabit tuvalde calisir ve gecerlilik
    maskesi ayni donusumle birlikte tasinir (augment.py). Bu fonksiyon
    artirmasiz tek goruntu incelemesi icindir.
    """
    path = Path(path)
    grid = canvas // STRIDE

    if boxes_norm is None:
        boxes_norm = read_yolo_labels(path.parents[1] / "labels" / f"{path.stem}.txt")

    img = load_image(path, expect_upright=expect_upright)
    img, meta = letterbox(img, canvas=canvas, scaleup=scaleup)

    boxes_canvas = letterbox_boxes(boxes_norm, meta)
    rows, cols, dx, dy = grid_cells(boxes_canvas, grid=grid)

    return {
        "image": to_tensor_array(img),
        "boxes": boxes_canvas,
        "rows": rows, "cols": cols, "dx": dx, "dy": dy,
        "valid_mask": valid_mask(meta, rows, cols, grid=grid),
        "meta": meta,
    }


# ------------------------------------------------------------------ kendi testi

def _test_worked_example():
    """Konusulan 1138x850 ornegini birebir dogrular (regresyon testi)."""
    img = Image.new("RGB", (1138, 850), (10, 20, 30))
    lb, m = letterbox(img)

    assert lb.size == (960, 960)
    assert (m.new_w, m.new_h) == (960, 717), (m.new_w, m.new_h)
    assert (m.left, m.top) == (0, 121)
    assert (m.right, m.bottom) == (0, 122)           # asimetrik dolgu
    assert m.scale_y != 960 / 1138                   # gercek olcek r degil

    boxes = np.array([[0.625923, 0.610941, 0.173989, 0.049412]])
    cv = letterbox_boxes(boxes, m)
    assert np.allclose(cv[0], [0.625923, 0.582338, 0.173989, 0.036905],
                       atol=1e-6), cv

    ar_orig = (boxes[0, 2] * 1138) / (boxes[0, 3] * 850)
    ar_cv = (cv[0, 2] * 960) / (cv[0, 3] * 960)
    assert abs(ar_orig - ar_cv) < 1e-3, (ar_orig, ar_cv)

    rows, cols, dx, dy = grid_cells(cv)
    assert (rows[0], cols[0]) == (69, 75), (rows[0], cols[0])
    assert abs(dx[0] - 0.1108) < 1e-3 and abs(dy[0] - 0.8806) < 1e-3

    mask = valid_mask(m, rows, cols)
    valid_rows = np.where(mask.any(axis=1))[0]
    assert (valid_rows[0], valid_rows[-1]) == (15, 104)
    assert abs(mask.mean() - 0.75) < 1e-9

    back = unletterbox_boxes(cv, m)
    assert np.allclose(back[0], boxes[0], atol=1e-6), back

    print(f"  1138x850 -> {m.new_w}x{m.new_h}  dolgu ust {m.top} / alt {m.bottom}"
          f"  oran {ar_orig:.4f} -> {ar_cv:.4f}"
          f"  hucre [{rows[0]},{cols[0]}]  gecerli %{100 * mask.mean():.1f}")


def _test_sizes():
    rng = np.random.default_rng(42)
    worst_rt, worst_ar = 0.0, 0.0

    sizes = [(4000, 3000), (1280, 960), (960, 1280), (1138, 850), (1280, 712),
             (1281, 719), (1024, 1024), (640, 480), (333, 500), (3000, 600)]

    for w0, h0 in sizes:
        img = Image.new("RGB", (w0, h0), (10, 20, 30))
        lb, m = letterbox(img)
        assert lb.size == (960, 960)
        assert m.left + m.new_w + m.right == 960
        assert m.top + m.new_h + m.bottom == 960

        n = 300
        boxes = np.column_stack([
            rng.uniform(0.10, 0.90, n), rng.uniform(0.10, 0.90, n),
            rng.uniform(0.02, 0.18, n), rng.uniform(0.01, 0.06, n),
        ])
        cv = letterbox_boxes(boxes, m)
        back = unletterbox_boxes(cv, m)
        worst_rt = max(worst_rt, float(np.abs(back - boxes).max()))

        ar0 = (boxes[:, 2] * w0) / (boxes[:, 3] * h0)
        ar1 = (cv[:, 2] * 960) / (cv[:, 3] * 960)
        worst_ar = max(worst_ar, float(np.abs(ar1 / ar0 - 1).max()))

        rows, cols, dx, dy = grid_cells(cv)
        assert dx.min() >= 0 and dx.max() < 1
        assert dy.min() >= 0 and dy.max() < 1

        mask = valid_mask(m, rows, cols)
        assert mask[rows, cols].all()

        print(f"  {w0:>5}x{h0:<5} -> {m.new_w:>3}x{m.new_h:<3} "
              f"pad(l={m.left:>3},t={m.top:>3},r={m.right:>3},b={m.bottom:>3})  "
              f"gecerli %{100 * mask.mean():5.1f}  "
              f"tasma {box_overflow_px(cv, m):+7.2f}px")

    print(f"\n  round-trip en buyuk hata : {worst_rt:.2e}")
    print(f"  oran sapmasi (bagil)     : {worst_ar:.2e}")
    assert worst_rt < 1e-6
    assert worst_ar < 1e-3


def _test_edges():
    # 1) bos etiket
    img = Image.new("RGB", (1280, 720), (0, 0, 0))
    _, m = letterbox(img)
    cv = letterbox_boxes(np.zeros((0, 4), dtype=np.float32), m)
    rows, cols, dx, dy = grid_cells(cv)
    assert cv.shape == (0, 4) and rows.size == 0
    assert valid_mask(m, rows, cols).shape == (GRID, GRID)
    assert box_overflow_px(cv, m) == float("-inf")

    # 2) kenardaki merkez -> indeks tasmasi olmamali
    edge = np.array([[1.0, 1.0, 0.02, 0.01]], dtype=np.float32)
    r, c, dx, dy = grid_cells(edge)
    assert (r[0], c[0]) == (119, 119)
    assert dx[0] < 1.0 and dy[0] < 1.0

    # 3) pozitif hucrenin zorla gecerli yapilmasi (top mod 8 == 5)
    img = Image.new("RGB", (1280, 712), (0, 0, 0))
    _, m = letterbox(img)
    assert m.top == 213 and m.top % 8 == 5
    b = np.array([[0.5, 213.5 / 960.0, 0.05, 0.004]], dtype=np.float32)
    r, c, _, _ = grid_cells(b)
    assert r[0] == 26
    assert not valid_mask(m)[r[0], c[0]]          # geometrik olarak gecersiz
    assert valid_mask(m, r, c)[r[0], c[0]]        # pozitif oldugu icin gecerli

    # 4) ayni hucreye iki kutu
    two = np.array([[0.5000, 0.5000, 0.05, 0.01],
                    [0.5020, 0.5020, 0.05, 0.01]], dtype=np.float32)
    r, c, _, _ = grid_cells(two)
    coll = find_cell_collisions(r, c)
    assert len(coll) == 1 and coll[0][2] == [0, 1]

    # 5) kare goruntu: dolgu yok, kutular hic degismemeli
    img = Image.new("RGB", (1280, 1280), (0, 0, 0))
    _, m = letterbox(img)
    assert (m.left, m.top, m.new_w, m.new_h) == (0, 0, 960, 960)
    b = np.array([[0.3, 0.4, 0.2, 0.05]], dtype=np.float32)
    assert np.allclose(letterbox_boxes(b, m), b, atol=1e-7)
    assert valid_mask(m).all()

    # 6) scaleup=False buyutmemeli
    img = Image.new("RGB", (640, 480), (0, 0, 0))
    _, m_up = letterbox(img, scaleup=True)
    _, m_no = letterbox(img, scaleup=False)
    assert (m_up.new_w, m_up.new_h) == (960, 720)
    assert (m_no.new_w, m_no.new_h) == (640, 480)

    # 7) tensor sekli ve dolgu degeri
    img = Image.new("RGB", (1280, 720), (0, 0, 0))
    lb, m = letterbox(img)
    arr = to_tensor_array(lb)
    assert arr.shape == (3, 960, 960) and arr.dtype == np.float32
    assert abs(float(arr[0, 0, 0]) - PAD_VALUE / 255.0) < 1e-6   # ust bant dolgu
    assert float(arr[0, m.top + 1, 0]) == 0.0                    # gercek goruntu

    # 8) meta collate gidis-donusu
    assert LetterboxMeta.from_dict(m.as_dict()) == m

    print("  bos etiket / kenar indeksi / zorla gecerli / cakisma / kare goruntu"
          " / scaleup / tensor / meta dict : hepsi gecti")


def _test_meta_ve_boyut():
    """meta_for_size == letterbox meta'si; image_size basliktan okur."""
    import tempfile
    for w0, h0 in [(1138, 850), (1281, 719), (333, 500), (960, 960), (640, 480)]:
        for up in (True, False):
            _, m = letterbox(Image.new("RGB", (w0, h0)), scaleup=up)
            assert meta_for_size(w0, h0, scaleup=up) == m, (w0, h0, up)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.jpg"
        Image.new("RGB", (1234, 567)).save(p)
        assert image_size(p) == (1234, 567)
    print("  meta_for_size letterbox ile birebir; image_size basliktan dogru")


def _test_atama():
    G = GRID
    # tek kutu, single: grid_cells ile ayni hucre
    b = np.array([[0.5123, 0.4321, 0.16, 0.035]], np.float32)
    r, c, o, k = assign_cells(b, mode="single")
    r0, c0, _, _ = grid_cells(b)
    assert (r.tolist(), c.tolist(), o.tolist(), k) == (r0.tolist(), c0.tolist(), [0], [])

    # center: merkez hucre dahil, hepsi kutunun icinde, yatayda yayilmis
    r, c, o, k = assign_cells(b, mode="center", radius=0.5)
    assert (r0[0], c0[0]) in set(zip(r.tolist(), c.tolist()))
    ax, ay = (c + 0.5) / G, (r + 0.5) / G
    assert (np.abs(ax - b[0, 0]) <= b[0, 2] / 2 + 1e-9).all()
    assert (np.abs(ay - b[0, 1]) <= b[0, 3] / 2 + 1e-9).all()
    nx, ny = len(set(c.tolist())), len(set(r.tolist()))
    assert nx > ny, (nx, ny)
    # 0.16*960=154 px, radius 0.5 -> +-38 px -> ~10 sutun; 0.035*960=34 px -> +-8 px -> ~2 satir
    assert 8 <= nx <= 11 and 1 <= ny <= 3, (nx, ny)

    # cok kucuk kutu: yalniz merkez hucre
    t = np.array([[0.30, 0.30, 0.006, 0.003]], np.float32)
    r, c, o, k = assign_cells(t, mode="center")
    assert len(r) == 1 and k == []

    # iki kutu ayni merkez hucresinde: single -> buyuk kazanir, kucuk kayip
    two = np.array([[0.5000, 0.5000, 0.05, 0.010],
                    [0.5020, 0.5020, 0.10, 0.020]], np.float32)
    _, _, o, k = assign_cells(two, mode="single")
    assert o.tolist() == [1] and k == [0]
    # center -> kucuk merkez hucresini alir; buyugun baska hucreleri var
    _, _, o, k = assign_cells(two, mode="center")
    assert k == [] and set(o.tolist()) == {0, 1}

    # bolgeler cakisiyor ama merkezler farkli: ikisi de hucre almali
    yan = np.array([[0.40, 0.5, 0.20, 0.04], [0.48, 0.5, 0.20, 0.04]], np.float32)
    _, _, o, k = assign_cells(yan, mode="center")
    assert k == [] and set(o.tolist()) == {0, 1}

    # kenardaki kutu: indeks tasmasi yok
    e = np.array([[0.999, 0.999, 0.05, 0.02]], np.float32)
    r, c, _, _ = assign_cells(e, mode="center")
    assert r.max() <= G - 1 and c.max() <= G - 1

    # basik kutu: merkez hucresinin anchor'u disarida, icte aday var -> atlanir
    # yc=0.5+3.5/960: merkez satir 60 (anchor y=60.5/120=0.50417), kutu 2 px
    # yuksek -> anchor kutu disinda; satir 60'in disinda aday yok -> korunur
    bas = np.array([[0.5, 0.5 + 3.5 / 960, 0.10, 2.0 / 960]], np.float32)
    r, c, _, k = assign_cells(bas, mode="center")
    assert k == [] and len(r) >= 1                  # hucresiz kalmadi
    # anchor'u kutunun icinde olan normal kutu: merkez hucre dahil
    r, c, _, _ = assign_cells(b, mode="center")
    assert (r0[0], c0[0]) in set(zip(r.tolist(), c.tolist()))

    # inner_mask: pozitiflerin hepsi icte, ic hucre sayisi >= pozitif
    m = inner_mask(b)
    r, c, _, _ = assign_cells(b, mode="center")
    assert m[r, c].all() and m.sum() >= len(r)
    print(f"  single == grid_cells; center {len(r)} hucre ({nx} sutun x {ny} satir), "
          f"cakisma kurallari ve inner_mask dogru")


if __name__ == "__main__":
    print("\n[0] meta/boyut")
    _test_meta_ve_boyut()
    print("\n[0b] hucre atamasi")
    _test_atama()
    print("\n[1] Konusulan ornek")
    _test_worked_example()
    print("\n[2] Boyut taramasi")
    _test_sizes()
    print("\n[3] Kenar durumlari")
    _test_edges()
    print("\nTUM KONTROLLER GECTI\n")
