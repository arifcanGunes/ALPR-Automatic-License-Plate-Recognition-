"""
test_v33.py - V3.3 degisikliklerinin GERCEK veriyle entegrasyon testi.

Calistirma (src klasorunden):
    python test_v33.py [VERI_KOKU]        # varsayilan: ../ (splits_small)

Ne dogrular:
  [1] Dataset: butun split'lerde single ve center atamasi hatasiz kuruluyor
      (cakisma yok); hedefteki her pozitif hucre ait oldugu gercek kutuyu
      tasiyor; ornek["boxes"] letterbox'lanmis etiketlerle birebir; pozitif
      hucreler kutunun icinde ve gecerli; ignore_mask pozitiflerle kesismiyor.
      (Goruntu cozulmez: hedefler yalniz etiket + boyuttan uretilir.)
  [2] train_box_bias basliktan hizli ve letterbox ile ayni meta'yla.
  [3] Artirma: yeni varsayilanlarla (normal acilar, olcek siniri) artirilmis
      kutularin en-boy orani ve genislik dagilimi val'e yakin mi; V3.2
      ayarlariyla karsilastirma.
  [4] Degerlendirme: eval.collect gercek kutu sayisi = etiket sayisi
      (cok hucreli atamada hedef tensorunden cozulse katlanirdi).
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import augment as AU
import dataset as DS
import eval as EV
import letterbox as LB
import model as M

KOK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]


class EtiketDataset(DS.PlateDataset):
    """Goruntuyu COZMEDEN hedef ureten Dataset (yalniz test icin).
    Goruntu yerine dolgu renginde bos tuval; meta basliktaki boyuttan."""

    def _load(self, idx):
        w, h = LB.image_size(self.paths[idx], expect_upright=self.expect_upright)
        meta = LB.meta_for_size(w, h, canvas=self.canvas, scaleup=self.scaleup)
        return Image.new("RGB", (self.canvas, self.canvas), (114,) * 3), meta


def _test_dataset():
    G = LB.GRID
    for assign in ("single", "center"):
        for split in ("train", "val", "test"):
            ds = EtiketDataset(KOK, split, collision="error", assign=assign,
                               ignore_inner=(assign == "center"))
            n_kutu = n_hucre = n_ign = 0
            hucre_sayilari = []
            for i in range(len(ds)):
                s = ds[i]
                p = ds.paths[i]
                w, h = LB.image_size(p)
                bek = LB.letterbox_boxes(
                    LB.read_yolo_labels(ds.lbl_dir / f"{p.stem}.txt"),
                    LB.meta_for_size(w, h))
                kutular = s["boxes"].numpy()
                assert np.allclose(kutular, bek, atol=1e-7), p.name

                t = s["target"].numpy()
                pos = t[0] > 0.5
                r, c = np.where(pos)
                assert s["valid_mask"].numpy()[r, c].all(), p.name
                assert not (s["ignore_mask"].numpy() & pos).any(), p.name
                hk = t[1:, r, c].T                               # (K,4)
                # her pozitif hucrenin kutusu gercek kutulardan biri
                for kk in hk:
                    assert np.abs(kutular - kk).max(axis=1).min() < 1e-6, p.name
                # her kutu en az bir hucre aldi; hucre merkezi kutunun icinde
                for kb in kutular:
                    ait = np.abs(hk - kb).max(axis=1) < 1e-6
                    assert ait.any(), p.name
                    ax, ay = (c[ait] + 0.5) / G, (r[ait] + 0.5) / G
                    if assign == "center":
                        icinde = ((np.abs(ax - kb[0]) <= kb[2] / 2 + 1e-9)
                                  & (np.abs(ay - kb[1]) <= kb[3] / 2 + 1e-9))
                        # merkez hucresi kutu disina dusebilir (cok kucuk kutu);
                        # digerleri icte olmali
                        assert icinde.sum() >= ait.sum() - 1, p.name
                    hucre_sayilari.append(int(ait.sum()))
                n_kutu += len(kutular)
                n_hucre += int(pos.sum())
                n_ign += int(s["ignore_mask"].sum())
            hs = np.array(hucre_sayilari)
            print(f"  {assign:<6} {split:<5} {len(ds):>4} goruntu {n_kutu:>4} kutu | "
                  f"kutu basina hucre ort {hs.mean():5.2f} min {hs.min()} "
                  f"max {hs.max():>3} | ignore {n_ign}")
            if assign == "single":
                assert (hs == 1).all()


def _test_bias():
    t0 = time.time()
    ds = DS.PlateDataset(KOK, "train", augment=None, collision="warn", strict=False)
    bb = DS.train_box_bias(ds)
    print(f"  train_box_bias: m_w {bb['m_w']:.6f}  m_h {bb['m_h']:.6f}  "
          f"({time.time()-t0:.1f} sn, goruntu cozulmeden)")
    assert 0.12 < bb["m_w"] < 0.2 and 0.025 < bb["m_h"] < 0.05


def _kutu_toplari(split):
    ds = EtiketDataset(KOK, split, collision="warn")
    out = []
    for p in ds.paths:
        w, h = LB.image_size(p)
        out.append(LB.letterbox_boxes(
            LB.read_yolo_labels(ds.lbl_dir / f"{p.stem}.txt"), LB.meta_for_size(w, h)))
    return out


def _test_artirma(n=2500):
    """affine_p=1 satirlari donusumun kendisini, 'egitim karisimi' satiri
    egitimde gercekte gorulen dagilimi (affine_p=0.5) olcer."""
    tr = _kutu_toplari("train")
    va = np.concatenate([b for b in _kutu_toplari("val") if len(b)])
    vo = va[:, 2] / va[:, 3]
    img = Image.new("RGB", (960, 960), (114,) * 3)
    valid = np.ones((960, 960), bool)

    def olc(aug):
        random.seed(0)
        oran, gen = [], []
        for k in range(n):
            b = tr[k % len(tr)]
            if not len(b):
                continue
            _, b2, _ = aug(img, b.copy(), valid)
            if len(b2):
                oran.extend((b2[:, 2] / b2[:, 3]).tolist())
                gen.extend((b2[:, 2] * 960).tolist())
        return np.array(oran), np.array(gen)

    eski = AU.Augment(aci_dagilimi="uniform", kutu_yontemi="kose",
                      max_plaka_px=None, antialias=False, affine_p=1.0,
                      flip_p=0, color_p=0)
    yeni = AU.Augment(affine_p=1.0, flip_p=0, color_p=0)
    karisim = AU.Augment(flip_p=0, color_p=0)                 # affine_p 0.5
    print(f"  {'':<22}{'oran p5':>8}{'oran p50':>9}{'gen p95':>9}{'>250px':>8}{'>349px':>8}")
    print(f"  {'val (gercek)':<22}{np.percentile(vo,5):>8.2f}{np.percentile(vo,50):>9.2f}"
          f"{np.percentile(va[:,2]*960,95):>9.0f}{100*(va[:,2]*960>250).mean():>7.1f}%"
          f"{100*(va[:,2]*960>349).mean():>7.1f}%")
    sonuc = {}
    for ad, a in (("V3.2 ayari (affine)", eski), ("V3.3 ayari (affine)", yeni),
                  ("V3.3 egitim karisimi", karisim)):
        o, g = olc(a)
        sonuc[ad] = (o, g)
        print(f"  {ad:<22}{np.percentile(o,5):>8.2f}{np.percentile(o,50):>9.2f}"
              f"{np.percentile(g,95):>9.0f}{100*(g>250).mean():>7.1f}%"
              f"{100*(g>349).mean():>7.1f}%")
    o, g = sonuc["V3.3 egitim karisimi"]
    for q in (5, 25, 50):                       # egitimde gorulen ~ val
        assert abs(np.percentile(o, q) - np.percentile(vo, q)) < 0.45, q
    assert (sonuc["V3.3 ayari (affine)"][1] > 349).mean() < 0.01


def _test_eval_gt():
    """eval.collect'in gercek kutu sayisi = val etiket sayisi (center atamada)."""
    ds = EtiketDataset(KOK, "val", collision="error", assign="center",
                       ignore_inner=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False,
                                         collate_fn=DS.collate_fn)
    M.build_model(box_param="ltrb").eval()
    # hizli olsun: modeli calistirmadan sahte ham cikti uret
    kay = []
    for b in loader:
        raw = torch.full((len(b["index"]), 5, 120, 120), -9.0)
        kay.extend(EV.kayitlar_batch(raw, b, "ltrb"))
    n_gt = sum(len(k["gt"]) for k in kay)
    n_etiket = sum(len(LB.read_yolo_labels(ds.lbl_dir / f"{p.stem}.txt"))
                   for p in ds.paths)
    n_hucre = sum(int((ds[i]["target"][0] > 0.5).sum()) for i in range(len(ds)))
    print(f"  val: gercek kutu {n_gt} = etiket {n_etiket} "
          f"(hedefte {n_hucre} pozitif hucre; eskisi gibi cozulse {n_hucre} sayilirdi)")
    assert n_gt == n_etiket


if __name__ == "__main__":
    print(f"veri koku: {KOK}")
    print("\n[1] Dataset, iki atama modu, butun split'ler")
    _test_dataset()
    print("\n[2] Kutu bias'i")
    _test_bias()
    print("\n[3] Artirma dagilimi (train kutulari, affine her cagrida)")
    _test_artirma()
    print("\n[4] Degerlendirme gercek kutu sayisi")
    _test_eval_gt()
    print("\nTUM ENTEGRASYON KONTROLLERI GECTI\n")
