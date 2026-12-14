"""
cache.py - Plaka Tespit Sistemi V3

Letterbox'lanmis 960x960 tuvalleri bir kez diske yazip memmap ile okur.
Her epoch'ta tekrarlanan JPEG cozme ve LANCZOS yeniden boyutlandirmayi
ortadan kaldirir.

Neden calisir: letterbox DETERMINISTIK. Ayni dosya her epoch'ta ayni tuvali
uretiyor. Artirma letterbox'tan SONRA geldigi icin (V3 bolum 8) onbellek
artirmayla uyumlu -- artirma yine her epoch calisir, yalnizca decode ve
resize adimlari gider.

Olculen (T4, batch 8, AMP, 2 worker):
    onbelleksiz  veri 414 ms/batch, uctan uca 487 ms  -> epoch ~93 sn
    beklenen     veri  ~40 ms/batch, GPU sinirli 286  -> epoch ~57 sn

Disk: goruntu basina 960*960*3 = 2.64 MB
    (V3.3 split'i) train 2498 -> 6.43 GB | val 250 -> 0.64 GB | test 250 -> 0.64 GB

V3.3: veri yeniden bolundu (dosyalar split'ler arasinda tasindi). Eski
onbellegin parmak izi tutmaz ve CachedPlateDataset hata verir; bir kez
cache.build(..., force=True) ile yeniden kur. Etiketler onbellege ALINMAZ,
her epoch diskteki labels/*.txt'den okunur. assign/radius/ignore_inner gibi
Dataset ayarlari **kw ile CachedPlateDataset'e gecer.

ONEMLI: onbellek YEREL diske yazilmali (config.CACHE_DIR, Colab'da /content). Drive'a (FUSE)
yazilirsa okuma JPEG cozmekten de yavas olur ve kota yer.

Onbellek oturum basina yeniden kurulur (Colab /content siliniyor). Kurulum
~2-3 dakika; ~4 epoch sonra kendini amorti eder.

Bayatlama: parmak izi (dosya adlari + boyutlari + canvas + scaleup) her
acilista dogrulanir. Veri, split veya letterbox ayarlari degisirse onbellek
reddedilir ve yeniden kurulmasi istenir.

Kullanim:
    import cache, config
    cache.build(D, config.CACHE_DIR)                    # bir kez, ~3 dk
    cache.verify(D, config.CACHE_DIR, 'train')          # istege bagli

    loaders = cache.build_dataloaders(D, config.CACHE_DIR,
                                      batch_size=8, num_workers=2,
                                      augment=augment.Augment())
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import letterbox as LB
from dataset import PlateDataset, collate_fn

__all__ = ["build", "verify", "CachedPlateDataset", "build_dataloaders",
           "cache_paths", "fingerprint"]


def cache_paths(cache_dir, split: str):
    d = Path(cache_dir)
    return d / f"{split}_images.u8", d / f"{split}_meta.json"


def fingerprint(paths, canvas: int, scaleup: bool) -> str:
    """Dosya adlari + boyutlari + letterbox ayarlari.

    mtime kullanilmiyor: Drive'dan kopyalama mtime'i degistiriyor ama icerik
    ayni kaliyor. Ad + boyut pratikte yeterli ve kararli.
    """
    h = hashlib.sha256()
    h.update(f"v1|{canvas}|{int(scaleup)}|{len(paths)}|".encode())
    for p in paths:
        h.update(f"{p.name}:{p.stat().st_size}|".encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------- kurma

def build(root,
          cache_dir,
          splits=("train", "val", "test"),
          canvas: int = LB.CANVAS,
          scaleup: bool = True,
          expect_upright: bool = True,
          log_every: int = 250,
          force: bool = False) -> dict:
    """Her split icin (N, canvas, canvas, 3) uint8 memmap + meta json yazar.

    Zaten guncel bir onbellek varsa atlar (force=True ile yeniden kurar).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ozet = {}

    for split in splits:
        npy, meta_path = cache_paths(cache_dir, split)

        # paths listesini Dataset ile AYNI sekilde kur (sirali, ayni uzantilar)
        ds = PlateDataset(root, split, canvas=canvas, scaleup=scaleup,
                          expect_upright=expect_upright, collision="warn",
                          strict=False)
        n = len(ds)
        fp = fingerprint(ds.paths, canvas, scaleup)

        if not force and meta_path.exists() and npy.exists():
            try:
                m = json.loads(meta_path.read_text())
                if m.get("fingerprint") == fp and npy.stat().st_size == \
                        n * canvas * canvas * 3:
                    print(f"{split:<6} guncel onbellek bulundu, atlandi "
                          f"({n} goruntu)")
                    ozet[split] = {"n": n, "durum": "atlandi"}
                    continue
            except Exception:
                pass

        print(f"{split:<6} {n} goruntu kuruluyor -> {npy}")
        t0 = time.time()
        mm = np.memmap(npy, dtype=np.uint8, mode="w+",
                       shape=(n, canvas, canvas, 3))
        kayitlar = []
        for i, p in enumerate(ds.paths):
            img = LB.load_image(p, expect_upright=expect_upright)
            img, meta = LB.letterbox(img, canvas=canvas, scaleup=scaleup)
            mm[i] = np.asarray(img, dtype=np.uint8)
            kayitlar.append({"name": p.name, **meta.as_dict()})
            if log_every and (i + 1) % log_every == 0:
                print(f"  {i+1}/{n}  {time.time()-t0:.0f} sn")
        mm.flush()
        del mm

        meta_path.write_text(json.dumps({
            "fingerprint": fp, "canvas": canvas, "scaleup": scaleup,
            "expect_upright": expect_upright, "n": n, "items": kayitlar,
        }))
        sure = time.time() - t0
        gb = npy.stat().st_size / 1024 ** 3
        print(f"{split:<6} bitti: {sure:.0f} sn, {gb:.2f} GB")
        ozet[split] = {"n": n, "sn": round(sure), "GB": round(gb, 2),
                       "durum": "kuruldu"}

    toplam = sum(cache_paths(cache_dir, s)[0].stat().st_size
                 for s in splits) / 1024 ** 3
    print(f"\ntoplam onbellek: {toplam:.2f} GB  ({cache_dir})")
    return ozet


# -------------------------------------------------------------------- okuma

class CachedPlateDataset(PlateDataset):
    """PlateDataset ile BIREBIR ayni, yalnizca _load onbellekten okuyor.

    Artirma, hedef atamasi, cakisma politikasi, maske -- hepsi degismeden
    ust siniftan geliyor. Bu kasitli: onbellekli ve onbelleksiz egitimlerin
    kiyaslanabilir olmasi icin yalnizca goruntu kaynagi degismeli.
    """

    def __init__(self, root, split, cache_dir, **kw):
        super().__init__(root, split, **kw)
        self.cache_dir = Path(cache_dir)
        npy, meta_path = cache_paths(self.cache_dir, split)
        if not (npy.exists() and meta_path.exists()):
            raise FileNotFoundError(
                f"{split} icin onbellek yok: {npy}. cache.build(...) calistir.")

        m = json.loads(meta_path.read_text())
        bekl = fingerprint(self.paths, self.canvas, self.scaleup)
        if m.get("fingerprint") != bekl:
            raise ValueError(
                f"{split} onbellegi BAYAT (parmak izi {m.get('fingerprint')} "
                f"!= {bekl}). Veri, split veya letterbox ayarlari degismis. "
                f"cache.build(..., force=True) ile yeniden kur.")
        if m["canvas"] != self.canvas or m["n"] != len(self.paths):
            raise ValueError(f"{split} onbellegi uyusmuyor: {m['canvas']} vs "
                             f"{self.canvas}, {m['n']} vs {len(self.paths)}")

        adlar = [k["name"] for k in m["items"]]
        if adlar != [p.name for p in self.paths]:
            raise ValueError(f"{split} onbellegindeki dosya sirasi farkli")

        self.metas = [LB.LetterboxMeta.from_dict(
            {k: v for k, v in it.items() if k != "name"}) for it in m["items"]]
        self._npy = npy
        self._mm = None          # worker'da tembel acilir (memmap pickle'lanmaz)

    @property
    def mm(self):
        if self._mm is None:
            self._mm = np.memmap(self._npy, dtype=np.uint8, mode="r",
                                 shape=(len(self.paths), self.canvas,
                                        self.canvas, 3))
        return self._mm

    def _load(self, idx: int):
        # kopya sart: PIL memmap tamponunu paylasir, artirma sonrasi
        # to_tensor_array zaten yeni dizi uretir ama paylasim riskli
        arr = np.array(self.mm[idx], dtype=np.uint8, copy=True)
        return Image.fromarray(arr), self.metas[idx]


def build_dataloaders(root, cache_dir, batch_size: int = 8,
                      num_workers: int = 2,
                      splits=("train", "val", "test"),
                      augment=None, collision: str = "error",
                      **ds_kwargs) -> dict[str, DataLoader]:
    """dataset.build_dataloaders'in onbellekli esdegeri.

    Artirma YALNIZ train'e uygulanir; val/test sabit kalir.
    """
    pin = torch.cuda.is_available()
    loaders = {}
    for s in splits:
        is_train = (s == "train")
        ds = CachedPlateDataset(root, s, cache_dir,
                                augment=augment if is_train else None,
                                collision=collision, **ds_kwargs)
        loaders[s] = DataLoader(
            ds, batch_size=batch_size, shuffle=is_train,
            num_workers=num_workers, pin_memory=pin, collate_fn=collate_fn,
            persistent_workers=(num_workers > 0), drop_last=False)
    return loaders


# --------------------------------------------------------------- dogrulama

def verify(root, cache_dir, split: str = "train", n: int | None = None,
           **ds_kwargs) -> dict:
    """Onbellekli ve onbelleksiz Dataset'in BIREBIR ayni ciktiyi verdigini
    dogrular. Artirma kapali olmali -- rastgelelik karsilastirmayi bozar.
    """
    a = PlateDataset(root, split, augment=None, **ds_kwargs)
    b = CachedPlateDataset(root, split, cache_dir, augment=None, **ds_kwargs)
    n = len(a) if n is None else min(n, len(a))

    en_kotu_img = en_kotu_t = 0.0
    t0 = time.time()
    for i in range(n):
        sa, sb = a[i], b[i]
        en_kotu_img = max(en_kotu_img,
                          (sa["image"] - sb["image"]).abs().max().item())
        en_kotu_t = max(en_kotu_t,
                        (sa["target"] - sb["target"]).abs().max().item())
        assert torch.equal(sa["valid_mask"], sb["valid_mask"]), a.paths[i].name
        assert sa["meta"] == sb["meta"], a.paths[i].name
        assert torch.allclose(sa["boxes"], sb["boxes"], atol=0), a.paths[i].name

    print(f"{split}: {n} ornek karsilastirildi ({time.time()-t0:.0f} sn)")
    print(f"  goruntu en buyuk fark : {en_kotu_img:.3e}")
    print(f"  hedef   en buyuk fark : {en_kotu_t:.3e}")
    print("  maske / meta / kutular: birebir ayni")
    assert en_kotu_img == 0.0 and en_kotu_t == 0.0, "onbellek birebir degil"
    print("  ONBELLEK DOGRULANDI")
    return {"n": n, "img": en_kotu_img, "target": en_kotu_t}


def benchmark(root, cache_dir, batch_size: int = 8, num_workers: int = 2,
              n_batch: int = 20, augment=None):
    """Onbellekli / onbelleksiz veri yukleme hizini karsilastirir."""
    import dataset as DS

    sonuc = {}
    for ad, kur in (("onbelleksiz", lambda: DS.build_dataloaders(
                        root, batch_size=batch_size, num_workers=num_workers,
                        splits=("train",), augment=augment)["train"]),
                    ("onbellekli", lambda: build_dataloaders(
                        root, cache_dir, batch_size=batch_size,
                        num_workers=num_workers, splits=("train",),
                        augment=augment)["train"])):
        dl = kur()
        it = iter(dl)
        next(it)                                   # worker baslatma disarida
        t0 = time.time()
        for _ in range(n_batch):
            next(it)
        ms = (time.time() - t0) / n_batch * 1000
        sonuc[ad] = ms
        print(f"  {ad:<12} {ms:>6.0f} ms/batch   "
              f"epoch {len(dl)*ms/1000:>5.0f} sn (yalniz veri)")
        del dl, it

    k = sonuc["onbelleksiz"] / max(1e-9, sonuc["onbellekli"])
    print(f"\n  veri yukleme {k:.1f}x hizlandi")
    return sonuc
