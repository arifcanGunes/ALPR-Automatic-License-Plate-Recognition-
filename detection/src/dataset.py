"""
dataset.py - Plaka Tespit Sistemi V3

letterbox.py'nin urettiklerini egitimin bekledigi tensorlere cevirir:
  goruntu     (3, 960, 960)  float32 [0,1]
  hedef       (5, 120, 120)  float32  -> objectness, dx, dy, w, h
  valid_mask  (120, 120)     bool
  meta        ters donusum icin dict

V3 kararlari:
  - Grid 120x120, stride 8, anchor-free, hucre basina tek kutu (bolum 3)
  - Her gercek kutunun merkezini iceren TEK hucre pozitif; komsu 3x3 ve
    ignore bandi yok
  - dx/dy hucre icinde [0,1); w/h son tuvale gore normalize
  - Dolgu hucreleri objectness kaybindan valid_mask ile cikarilir
  - Iki kutu ayni hucreye duserse SESSIZCE kucugu secme: once uyari/hata
    ve ornek kaydi (bolum 3)
  - Ilk surum artirmasiz. Artirma acildiginda sira: letterbox -> 960 sabit
    tuvalde tek bilesik affine -> gecerlilik maskesi birlikte donusturulur
    -> tek merkez atamasi ve valid_mask EN SON hesaplanir (bolum 8)

Hedef kanallarinin sirasi modelin cikti sirasiyla ayni olmak zorundadir.

V3.3 degisiklikleri:
  - HEDEF KANALLARI: 1-4 artik pozitif hucrenin ait oldugu GERCEK KUTU
    [xc, yc, w, h] (tuvale gore). V3'te (dx, dy, w, h) idi. Model
    parametrizasyonundan (sigmoid/ltrb) bagimsiz; loss tahmini
    model.decode_boxes ile cozup bu kutuyla karsilastirir.
  - assign = "single" (V3, tek merkez hucresi) | "center" (kutuya oranli
    merkez bolgesi, radius). Bkz. letterbox.assign_cells.
  - Cakisma artik "hic hucre alamayan kutu" demek. single modda bu V3'teki
    ayni-hucre cakismasiyla birebir ayni; center modda cok daha nadir.
  - ignore_inner=True: kutunun icinde olup pozitif SECILMEYEN hucreler
    "ignore_mask" ile objectness loss'undan cikarilir (yalniz loss).
    ONERILMEZ (varsayilan False): olculen ezberleme deneyinde bu hucreler
    NMS'ten kacan yanlis pozitifler uretti (bkz. train.py).
  - ornek["boxes"] artik cakismada dusurulenler DAHIL butun gercek kutular.
    Degerlendirme gercek kutulari BURADAN alir, hedef tensorunden degil:
    cok hucreli atamada hedef tensorunden cozmek her plakayi hucre sayisi
    kadar cogaltirdi.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import letterbox as LB

__all__ = [
    "PlateDataset", "collate_fn", "decode_target",
    "build_dataloaders", "train_box_bias", "CollisionRecord",
]

# V3.3: hedef kanallari 1-4 gercek kutu. Eski adlar uyumluluk icin duruyor.
CH_X, CH_Y = 1, 2

# hedef tensorunun kanal sirasi
CH_OBJ, CH_DX, CH_DY, CH_W, CH_H = 0, 1, 2, 3, 4


@dataclass
class CollisionRecord:
    """Hucre alamayan kutunun kaydi (V3 bolum 3: ornek kaydi).

    V3.3: row/col -1 ise kayit "hic hucre alamayan kutu" demektir.
    """
    index: int
    name: str
    row: int
    col: int
    boxes: np.ndarray          # ilgili kutular, tuvale gore normalize

    def __str__(self) -> str:
        alan = (self.boxes[:, 2] * self.boxes[:, 3] * LB.CANVAS ** 2)
        yer = (f"hucre [{self.row},{self.col}] icinde" if self.row >= 0
               else "hucre alamayan")
        return (f"{self.name}: {yer} {len(self.boxes)} kutu, "
                f"alanlar {np.round(alan, 1).tolist()} px²")


class PlateDataset(Dataset):
    """splits/<split>/{images,labels} klasorunu okur.

    Parametreler
    ------------
    root        : split koku (icinde train/ val/ test/)
    split       : "train" | "val" | "test"
    augment     : None (ilk surum) veya cagrilabilir bir nesne.
                  Imza: (img_pil_960, boxes_canvas, valid_px) ->
                        (img_pil_960, boxes_canvas, valid_px)
                  letterbox'tan SONRA, hedef atamasindan ONCE cagrilir.
                  valid_px (960,960) bool; donusumle acilan alanlari False
                  yapmak ve goruntude ayni yerleri 114 ile doldurmak
                  augment'in isidir.
    collision   : "error" | "warn" | "keep_larger"
                  error       : hata firlatir (artirmasiz veride dogru secim)
                  warn        : uyarir, buyuk kutuyu tutar, kaydi saklar
                  keep_larger : sessizce buyuk kutuyu tutar (kayit yine tutulur)
    strict      : bozuk etiket (w<=0, h<=0, aralik disi) hata verir

    Not: num_workers > 0 iken her worker Dataset'in bir kopyasini alir, bu
    yuzden self.collisions ana surece geri donmez. Cakisma taramasini
    num_workers=0 ile veya ayri bir gecis olarak yap.
    """

    def __init__(self,
                 root,
                 split: str,
                 canvas: int = LB.CANVAS,
                 stride: int = LB.STRIDE,
                 augment=None,
                 collision: str = "error",
                 strict: bool = True,
                 scaleup: bool = True,
                 expect_upright: bool = True,
                 assign: str = "single",
                 radius: float = 0.5,
                 ignore_inner: bool = False,
                 max_radius_cells: tuple[float, float] | None = (5.0, 2.0)):
        if collision not in {"error", "warn", "keep_larger"}:
            raise ValueError(f"collision: beklenmeyen deger {collision!r}")
        if assign not in LB.ASSIGN_MODES:
            raise ValueError(f"assign: {assign!r}, beklenen {LB.ASSIGN_MODES}")
        if not (0.0 < radius <= 1.0):
            raise ValueError(f"radius (0,1] araliginda olmali: {radius}")

        self.root = Path(root)
        self.split = split
        self.canvas = canvas
        self.stride = stride
        self.grid = canvas // stride
        self.augment = augment
        self.collision = collision
        self.strict = strict
        self.scaleup = scaleup
        self.expect_upright = expect_upright
        self.assign = assign
        self.radius = float(radius)
        self.ignore_inner = bool(ignore_inner)
        self.max_radius_cells = (None if max_radius_cells is None
                                 else tuple(float(v) for v in max_radius_cells))
        # artirma da "bu donusum bir plakayi hucresiz birakir mi" kontrolunu
        # AYNI atama kuraliyla yapmali
        if augment is not None and hasattr(augment, "ayarla_atama"):
            augment.ayarla_atama(assign, self.radius, self.max_radius_cells)

        self.img_dir = self.root / split / "images"
        self.lbl_dir = self.root / split / "labels"
        if not self.img_dir.is_dir():
            raise FileNotFoundError(f"{self.img_dir} yok")

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.paths = sorted(p for p in self.img_dir.iterdir()
                            if p.suffix.lower() in exts)
        if not self.paths:
            raise FileNotFoundError(f"{self.img_dir} icinde goruntu yok")

        self.collisions: list[CollisionRecord] = []

    def __len__(self) -> int:
        return len(self.paths)

    # ------------------------------------------------------------------ oku

    def _read_boxes(self, path: Path) -> np.ndarray:
        boxes = LB.read_yolo_labels(self.lbl_dir / f"{path.stem}.txt")
        if not self.strict or len(boxes) == 0:
            return boxes

        bad = (boxes[:, 2] <= 0) | (boxes[:, 3] <= 0)
        bad |= (boxes[:, 0] < 0) | (boxes[:, 0] > 1)
        bad |= (boxes[:, 1] < 0) | (boxes[:, 1] > 1)
        if bad.any():
            raise ValueError(f"{path.name}: bozuk etiket satiri "
                             f"{np.where(bad)[0].tolist()} -> {boxes[bad].tolist()}")
        return boxes

    # --------------------------------------------------------------- hedef

    def _build_target(self, boxes_canvas, rows, cols, obj):
        """(5, G, G) hedef. Pozitif hucrede [1, xc, yc, w, h] (ait oldugu
        kutu); negatif hucrelerde bes kanal da sifir."""
        t = np.zeros((5, self.grid, self.grid), dtype=np.float32)
        if len(rows) == 0:
            return t
        t[CH_OBJ, rows, cols] = 1.0
        t[1:, rows, cols] = boxes_canvas[obj].T
        return t

    def _handle_collisions(self, idx, path, boxes_canvas, kayip):
        """Hic hucre alamayan kutular icin V3 politikasi.

        single modda kayip = V3'teki "ayni hucreye dusen kucuk kutu"
        (buyuk kutu tutulur). center modda bir kutunun butun aday hucreleri
        baska kutulara gittiyse olur; pratikte cok nadir.
        """
        if not kayip:
            return
        kayitlar = [CollisionRecord(idx, path.name, -1, -1,
                                    boxes_canvas[[i]]) for i in kayip]
        self.collisions.extend(kayitlar)
        if self.collision == "error":
            raise ValueError(
                "Hucre alamayan kutu var (cakisma). "
                + " | ".join(str(k) for k in kayitlar)
                + " -- V3: sessizce kutu dusurme. collision='warn' ile "
                  "devam edebilir veya etiketi incelersin.")
        if self.collision == "warn":
            for k in kayitlar:
                warnings.warn(f"cakisma: {k}", RuntimeWarning, stacklevel=2)

    # ----------------------------------------------------------- getitem

    def _load(self, idx: int):
        """idx -> (letterbox'lanmis PIL goruntu, LetterboxMeta).

        Ayri bir metot, cunku onbellek (cache.py) yalnizca BURAYI degistirir:
        diskteki hazir tuvali okur, JPEG cozme ve LANCZOS adimlarini atlar.
        Geri kalan her sey -- artirma, hedef atamasi, cakisma, maske -- ayni
        kalmali, yoksa onbellekli ve onbelleksiz egitimler kiyaslanamaz.
        """
        img = LB.load_image(self.paths[idx], expect_upright=self.expect_upright)
        return LB.letterbox(img, canvas=self.canvas, scaleup=self.scaleup)

    def __getitem__(self, idx: int) -> dict:
        path = self.paths[idx]

        # 1) oku ve letterbox
        boxes_orig = self._read_boxes(path)
        img, meta = self._load(idx)
        boxes = LB.letterbox_boxes(boxes_orig, meta)

        # 2) artirma: sabit tuvalde, hedef atamasindan ONCE (V3 bolum 8)
        valid_px = None
        if self.augment is not None:
            valid_px = _rect_mask_px(meta)
            img, boxes, valid_px = self.augment(img, boxes, valid_px)
            boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

        # 3) hucre atamasi ve maske EN SON
        rows, cols, obj, kayip = LB.assign_cells(
            boxes, grid=self.grid, mode=self.assign, radius=self.radius,
            max_radius_cells=self.max_radius_cells)
        self._handle_collisions(idx, path, boxes, kayip)

        if valid_px is None:
            mask = LB.valid_mask(meta, rows, cols,
                                 grid=self.grid, stride=self.stride)
        else:
            mask = _sample_cell_centers(valid_px, self.grid, self.stride)
            if len(rows):
                mask = mask.copy()
                mask[rows, cols] = True        # pozitifler kosulsuz gecerli

        target = self._build_target(boxes, rows, cols, obj)

        if self.ignore_inner and len(boxes):
            ign = LB.inner_mask(boxes, grid=self.grid)
            ign[rows, cols] = False              # pozitifler asla yok sayilmaz
        else:
            ign = np.zeros((self.grid, self.grid), dtype=bool)

        return {
            "image": torch.from_numpy(LB.to_tensor_array(img)),
            "target": torch.from_numpy(target),
            "valid_mask": torch.from_numpy(mask),
            "ignore_mask": torch.from_numpy(ign),
            "boxes": torch.from_numpy(np.ascontiguousarray(boxes)),
            "meta": meta.as_dict(),
            "index": idx,
        }


# ------------------------------------------------------------ yardimcilar

def _rect_mask_px(meta: LB.LetterboxMeta) -> np.ndarray:
    """(canvas, canvas) bool: gercek goruntu dikdortgeni. Artirma bunu dondurur."""
    m = np.zeros((meta.canvas, meta.canvas), dtype=bool)
    x0, y0, x1, y1 = meta.image_rect
    m[y0:y1, x0:x1] = True
    return m


def _sample_cell_centers(valid_px: np.ndarray, grid: int, stride: int) -> np.ndarray:
    """Piksel maskesini hucre MERKEZLERINDEN ornekler.

    Hedef atamasiyla ayni "merkez noktasi" kuralini kullanir; iki yerin
    kenar durumlarinda celismemesi icin.
    """
    c = ((np.arange(grid) * stride) + stride // 2).astype(np.int64)
    c = np.clip(c, 0, valid_px.shape[0] - 1)
    return valid_px[np.ix_(c, c)]


def decode_target(target, grid: int | None = None, threshold: float = 0.5):
    """Hedef tensoru -> (boxes, rows, cols), tuvale gore normalize.

    V3.3: kanal 1-4 gercek kutu oldugu icin cozumleme dogrudan okumadir.
    Cok hucreli atamada ayni kutu birden fazla hucrede durur; boxes
    TEKILLESTIRILIR (rows/cols her kutunun ilk hucresi). Degerlendirme icin
    bunu degil ornek["boxes"]'i kullan: cakismada dusurulen kutular
    hedefte yoktur ama gercek plakadir.

    Model ciktisi icin model.decode_predictions kullan; bu fonksiyon
    yalnizca HEDEF icindir.

    target: (5,G,G) veya (B,5,G,G) tensor/dizi. Batch verilirse liste doner.
    """
    t = torch.as_tensor(target)
    if t.dim() == 4:
        return [decode_target(t[i], grid, threshold) for i in range(t.shape[0])]
    if t.dim() != 3 or t.shape[0] != 5:
        raise ValueError(f"(5,G,G) bekleniyordu, sekil {tuple(t.shape)}")

    rows, cols = torch.where(t[CH_OBJ] > threshold)
    if rows.numel() == 0:
        return (torch.zeros((0, 4), dtype=torch.float32),
                rows.to(torch.long), cols.to(torch.long))

    boxes = t[1:, rows, cols].T.float().cpu()
    _, ilk = np.unique(boxes.numpy(), axis=0, return_index=True)
    ilk = torch.as_tensor(np.sort(ilk), dtype=torch.long)
    return boxes[ilk], rows.cpu()[ilk].long(), cols.cpu()[ilk].long()


def collate_fn(batch: list[dict]) -> dict:
    """Kutu sayisi goruntuden goruntuye degisir; onlari liste olarak tutar.

    Geri kalan her sey sabit sekilli oldugu icin stack edilir.
    """
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "target": torch.stack([b["target"] for b in batch]),
        "valid_mask": torch.stack([b["valid_mask"] for b in batch]),
        "ignore_mask": torch.stack([b["ignore_mask"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "meta": {k: torch.tensor([b["meta"][k] for b in batch])
                 for k in batch[0]["meta"]},
        "index": torch.tensor([b["index"] for b in batch]),
    }


def build_dataloaders(root,
                      batch_size: int = 8,
                      num_workers: int = 2,
                      splits=("train", "val", "test"),
                      augment=None,
                      collision: str = "error",
                      **ds_kwargs) -> dict[str, DataLoader]:
    """V3 bolum 9: train shuffle=True, val/test False; CUDA varsa pin_memory.

    Artirma YALNIZ train'e uygulanir; validation/test sabit kalir.
    """
    pin = torch.cuda.is_available()
    loaders = {}
    for s in splits:
        is_train = (s == "train")
        ds = PlateDataset(root, s,
                          augment=augment if is_train else None,
                          collision=collision, **ds_kwargs)
        loaders[s] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=collate_fn,
            persistent_workers=(num_workers > 0),
            drop_last=False,
        )
    return loaders


def train_box_bias(dataset: PlateDataset, eps: float = 1e-6):
    """Kutu bias'i icin [0, 0, logit(m_w), logit(m_h)] doner.

    V3 bolum 6 ve 9: medyanlar YALNIZ train'den, letterbox sonrasi,
    ARTIRMASIZ normalize kutulardan hesaplanir. Baska split veya artirma
    acikken cagrilirsa hata verir.
    """
    if dataset.split != "train":
        raise ValueError(f"yalniz train'den hesaplanir, split={dataset.split!r}")
    if dataset.augment is not None:
        raise ValueError("artirma kapaliyken hesaplanmali (medyani kaydirir)")

    ws, hs = [], []
    for p in dataset.paths:
        gt = LB.read_yolo_labels(dataset.lbl_dir / f"{p.stem}.txt")
        if len(gt) == 0:
            continue
        # V3.3: yalniz basliktan boyut; letterbox ile ayni meta (meta_for_size)
        w0, h0 = LB.image_size(p, expect_upright=dataset.expect_upright)
        meta = LB.meta_for_size(w0, h0, canvas=dataset.canvas,
                                scaleup=dataset.scaleup)
        cv = LB.letterbox_boxes(gt, meta)
        ws.extend(cv[:, 2].tolist())
        hs.extend(cv[:, 3].tolist())

    if not ws:
        raise ValueError("train'de hic kutu yok")

    m_w = float(np.clip(np.median(ws), eps, 1 - eps))
    m_h = float(np.clip(np.median(hs), eps, 1 - eps))
    logit = lambda p: float(np.log(p / (1 - p)))
    return {"m_w": m_w, "m_h": m_h,
            "bias": [0.0, 0.0, logit(m_w), logit(m_h)]}
