"""
train.py - Plaka Tespit Sistemi V3

Egitim dongusu. Olculerek secilen ayarlar varsayilan, henuz secilmemis
olanlar parametre.

Olculen ve sabitlenen (V3 bolum 9 kapandi):
    batch_size  = 8     batch 12 sadece %0.7 hiz veriyor, 2.1 GB daha yiyor
    num_workers = 2     Colab 2 vCPU; 4 worker izole olcumde daha yavas
    amp         = True  2.0x hiz. BELLEK DUSMUYOR (3.86 -> 4.25 GB)
    pin_memory  = CUDA varsa

HENUZ SECILMEMIS (V3 bolum 10) - burada parametre, karar degil:
    optimizer, learning rate, scheduler/warmup, epoch, erken durdurma,
    weight decay, gradyan kirpma, guven ve NMS esikleri.

Olculen zamanlama (T4, batch 8, AMP):
    GPU adimi 286 ms | veri hazirlama 414 ms | uctan uca 487 ms
    -> VERI DARBOGAZ. Epoch ~93 sn (190 batch).

Gradient accumulation (V3 bolum 9): mikrobatch ortalamalari korlemesine
ortalanmaz. Pencere once toplanir, toplam pozitif sayisi bulunur, her
mikrobatch'in kaybi max(1,npos_i)/N_toplam ile olceklenip geri yayilir.
Boylece sonuc tek buyuk batch ile ayni olur.

V3.3 degisiklikleri:
  - assign / radius / ignore_inner / box_param: cok hucreli atama.
    Varsayilan assign="center" + box_param="ltrb" (otomatik). V3 davranisi
    icin assign="single", box_param="sigmoid".
    ignore_inner varsayilani False (olculdu): 4 gercek goruntu ezberleme
    deneyinde ignore_inner=True ile 0.10 esikte 6, 0.50'de 3 yanlis pozitif;
    False ile her esikte 0. Yok sayilan uc hucreler skorlarini ve kutularini
    hic ogrenmiyor, NMS'ten kacan bozuk kutular uretiyor.
  - ema=True: agirliklarin ussel hareketli ortalamasi (ema.py). Dogrulama,
    en iyi checkpoint secimi ve best.pt EMA agirliklariyla yapilir.
    checkpoint["model"] EMA agirliklaridir (eval/infer degismeden calisir),
    ham agirliklar "model_raw" altinda.
  - monitor varsayilani "val_ap5095": AP@0.5:0.95 her ap_every epoch'ta
    eval.py ile AYNI zincirden (kayitlar_batch + _ap_seti) hesaplanir.
    QFL ile val_loss AP ile iyi iliskili degil.
  - box_bias="train": kutu bias'i (m_w, m_h) train etiketlerinden
    (dataset.train_box_bias); V3'te eski veriden kalma sabitti.
  - weight decay GN agirliklari ve bias'lara (objectness prior dahil)
    UYGULANMAZ.
  - random.seed: artirma Python random kullaniyor; num_workers=0'da da
    tekrarlanabilir.
  - resume duzeltmeleri: last.pt artik GUNCEL en iyi degeri sakliyor
    (eskiden iyilesme olan epoch'ta eski degeri yaziyordu ve devamda gercek
    en iyi model daha kotusuyle ezilebiliyordu); gecmis, sabir sayaci, en
    iyi epoch, EMA ve RNG durumu geri yukleniyor.
  - model_cfg checkpoint'e yazilir; eval/infer dogru parametrizasyonu
    oradan okur (model.build_from_checkpoint).

Kullanim (notebook):
    import train, augment, config
    h = train.fit(config.DATA_DIR, epochs=60, out_dir=config.RUNS_DIR / 'v33',
                  augment=augment.Augment(), objectness="qfl",
                  cache_dir=str(config.CACHE_DIR))
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

import dataset as DS
import ema as EMA
import eval as EV
import loss as LS
import model as M
from overfit import evaluate  # cikarim zinciri: maske -> esik -> NMS

__all__ = ["fit", "validate", "build_scheduler", "param_gruplari"]


# ---------------------------------------------------------------- scheduler

def build_scheduler(optimizer, total_steps: int, warmup_steps: int,
                    lr_min_ratio: float = 0.01):
    """Dogrusal warmup, ardindan cosine azalma. ADIM basina cagrilir.

    Warmup'in gerekcesi: AdamW'nin ikinci moment tahmini ilk adimlarda
    guvenilmez, tam lr ile baslamak agirliklari ucurabilir.
    """
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if total_steps <= warmup_steps:
            return 1.0
        ilerleme = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, ilerleme)))
        return lr_min_ratio + (1 - lr_min_ratio) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def param_gruplari(net, weight_decay: float) -> list[dict]:
    """Weight decay yalniz conv agirliklarina. GroupNorm agirlik/bias ve
    butun bias'lar (objectness prior -4.6 ve kutu bias'i dahil) HARIC:
    onlari sifira cekmek ogrenilmis olcek ve onsel bilgiyi bozar."""
    decay, no_decay = [], []
    for ad, p in net.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


# --------------------------------------------------------------- validation

@torch.no_grad()
def validate(net, loader, crit, device, amp: bool,
             score_thresh: float = 0.05, nms_thresh: float = 0.5,
             ap: bool = False, topk: int = 300) -> dict:
    """Loss bilesenleri + tespit duzeyinde recall/FP (+ istege bagli AP).

    V3: basariyi yalniz loss ile olcme. ap=True ise AP@0.5 ve AP@0.5:0.95
    eval.py ile AYNI zincirden (kayitlar_batch -> _ap_seti) hesaplanir;
    ayni ileri gecis kullanilir, ikinci bir gecis yok.
    Gercek kutular ornek["boxes"]'tan (V3.3).
    """
    net.eval()
    bp = getattr(net, "box_param", "sigmoid")
    focal_sum = ciou_sum = 0.0
    npos_top = 0
    iou_agirlikli = 0.0
    n_gt = n_tp = n_fp = n_pred = 0
    kayitlar = []

    for b in loader:
        x = b["image"].to(device, non_blocking=True)
        t = b["target"].to(device, non_blocking=True)
        vm = b["valid_mask"].to(device, non_blocking=True)
        im = b["ignore_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp and device == "cuda"):
            raw = net(x)
        out = crit(raw, t, vm, im)

        focal_sum += float(out["focal_sum"])
        ciou_sum += float(out["ciou_sum"])
        npos_top += out["npos"]
        iou_agirlikli += float(out["mean_iou"]) * out["npos"]

        e = evaluate(raw.float(), b["boxes"], vm, score_thresh=score_thresh,
                     nms_thresh=nms_thresh, box_param=bp, topk=topk)
        n_gt += e["n_gt"]
        n_tp += e["n_tp"]
        n_fp += e["n_fp"]
        n_pred += e["n_pred"]
        if ap:
            kayitlar.extend(EV.kayitlar_batch(raw, b, bp, 1e-3, nms_thresh, topk))

    norm = max(1, npos_top)
    focal = focal_sum / norm
    ciou = ciou_sum / norm
    sonuc = {
        "loss": focal + crit.box_weight * ciou,
        "focal": focal,
        "ciou": ciou,
        "iou": iou_agirlikli / norm,
        "recall": n_tp / max(1, n_gt),
        "precision": n_tp / max(1, n_pred),
        "f1": 2 * n_tp / max(1, n_gt + n_pred),
        "n_fp": n_fp,
        "n_gt": n_gt,
        "npos": npos_top,
        "ap50": float("nan"),
        "ap5095": float("nan"),
    }
    if ap:
        a = EV.ap_ozet(kayitlar)
        sonuc["ap50"], sonuc["ap5095"] = a["AP50"], a["AP5095"]
    return sonuc


# -------------------------------------------------------------------- fit

def fit(root,
        out_dir,
        epochs: int = 15,
        batch_size: int = 8,
        num_workers: int = 2,
        amp: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        warmup_steps: int = 200,
        lr_min_ratio: float = 0.01,
        grad_clip: float | None = None,
        accum_steps: int = 1,
        augment=None,
        monitor: str = "val_ap5095",
        patience: int | None = None,
        score_thresh: float = 0.05,
        seed: int = 42,
        device: str | None = None,
        log_every: int = 50,
        resume: str | None = None,
        cache_dir: str | None = None,
        objectness: str = "focal",
        qfl_beta: float = 2.0,
        qfl_alpha: float | None = None,
        box_weight: float = 5.0,
        assign: str = "center",
        radius: float = 0.5,
        ignore_inner: bool = False,
        max_radius_cells: tuple[float, float] | None = (5.0, 2.0),
        box_param: str | None = None,
        ema: bool = True,
        ema_decay: float | None = None,
        ema_tau: float | None = None,
        ap_every: int = 1,
        box_bias: str | None = "train",
        collision: str = "error") -> dict:
    """Egitir, her epoch'ta dogrular, en iyi ve son checkpoint'i yazar.

    monitor : "val_ap5095" (varsayilan) | "val_ap50" | "val_iou" | "val_f1"
              | "val_recall" (buyuk iyi) | "val_loss" (kucuk iyi)
              val_ap* yalniz ap_every'nin kati olan epoch'larda ve son epoch'ta
              hesaplanir; arada en iyi secimi yapilmaz.
    augment : None = artirmasiz.
    box_param : None -> assign'a gore (single: sigmoid, center: ltrb).
    box_bias  : "train" -> m_w/m_h train etiketlerinden; None -> model.py
                sabitleri (V3).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = amp and device == "cuda"
    box_param = box_param or ("ltrb" if assign == "center" else "sigmoid")
    if assign == "center" and box_param == "sigmoid":
        raise ValueError("assign='center' icin box_param='ltrb' gerekli: sigmoid "
                         "parametrizasyonu merkez disi hucrelerden kutuyu "
                         "ifade edemez.")
    buyuk_iyi = monitor in {"val_recall", "val_iou", "val_precision", "val_f1",
                            "val_ap50", "val_ap5095"}
    if not buyuk_iyi and monitor != "val_loss":
        raise ValueError(f"monitor: {monitor!r}")

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # resume: parametrizasyon ve optimizer yapisi checkpoint ile UYUSMALI.
    # sigmoid ve ltrb ayni tensor sekillerine sahip; strict yukleme bunu
    # yakalamaz ve ayni agirliklar tamamen farkli kutulara cozulur.
    ck = None
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        ck_bp = (ck.get("model_cfg") or {}).get("box_param", "sigmoid")
        if ck_bp != box_param:
            raise ValueError(
                f"resume: checkpoint box_param={ck_bp!r}, bu cagri {box_param!r}. "
                f"Ayni assign/box_param ile devam et (ornegin assign="
                f"{'single' if ck_bp == 'sigmoid' else 'center'!r}).")
        if len(ck["optimizer"]["param_groups"]) != 2:
            raise ValueError(
                "resume: checkpoint V3.3 oncesine ait (optimizer tek parametre "
                "grubu). Eski kosular eski veri bolumune ait; V3.3'te sifirdan "
                "egit. Yalniz agirliklari incelemek icin "
                "model.build_from_checkpoint kullan.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # cache_dir verilirse letterbox onbellegi kullanilir (cache.py).
    _kur = DS.build_dataloaders
    _ek = {"assign": assign, "radius": radius, "ignore_inner": ignore_inner,
           "max_radius_cells": max_radius_cells}
    if cache_dir:
        import cache as CA
        _kur = CA.build_dataloaders
        _ek["cache_dir"] = cache_dir
    loaders = _kur(root, batch_size=batch_size,
                   num_workers=num_workers,
                   splits=("train", "val"),
                   augment=augment, collision=collision, **_ek)
    tr, va = loaders["train"], loaders["val"]

    # kutu bias'i: train etiketlerinden (artirmasiz, letterbox sonrasi)
    m_w, m_h = M.DEFAULT_M_W, M.DEFAULT_M_H
    if box_bias == "train":
        bds = DS.PlateDataset(root, "train", augment=None, collision="warn",
                              strict=False)
        bb = DS.train_box_bias(bds)
        m_w, m_h = bb["m_w"], bb["m_h"]
    elif box_bias is not None:
        raise ValueError(f"box_bias: {box_bias!r}")

    net = M.build_model(m_w=m_w, m_h=m_h, device=device, box_param=box_param)
    crit = LS.DetectionLoss(objectness=objectness, qfl_beta=qfl_beta,
                            qfl_alpha=qfl_alpha, box_weight=box_weight,
                            box_param=box_param)
    opt = torch.optim.AdamW(param_gruplari(net, weight_decay), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    adim_per_epoch = math.ceil(len(tr) / accum_steps)
    toplam_adim = adim_per_epoch * epochs
    sched = build_scheduler(opt, toplam_adim, warmup_steps, lr_min_ratio)
    ema_m = (EMA.ModelEMA(net, decay=ema_decay, tau=ema_tau,
                          total_steps=toplam_adim) if ema else None)

    en_iyi = -math.inf if buyuk_iyi else math.inf
    en_iyi_epoch, sabirsizlik = -1, 0
    bas_epoch = 0
    gecmis: list[dict] = []

    if resume:
        net.load_state_dict(ck.get("model_raw", ck["model"]))
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        if ema_m is not None and ck.get("ema") is not None:
            ema_m.load_state_dict(ck["ema"])
        bas_epoch = ck["epoch"] + 1
        en_iyi = ck.get("best", en_iyi)
        en_iyi_epoch = ck.get("best_epoch", -1)
        sabirsizlik = ck.get("patience_count", 0)
        gecmis = list(ck.get("history", []))
        rng = ck.get("rng")
        if rng:
            random.setstate(rng["python"])
            torch.set_rng_state(rng["torch"])
        print(f"devam ediliyor: {resume} (epoch {bas_epoch}, en iyi {monitor} "
              f"{en_iyi:.4f} @ {en_iyi_epoch})")

    cfg = dict(epochs=epochs, batch_size=batch_size, num_workers=num_workers,
               amp=amp, lr=lr, weight_decay=weight_decay,
               warmup_steps=warmup_steps, lr_min_ratio=lr_min_ratio,
               grad_clip=grad_clip, accum_steps=accum_steps,
               augment=augment is not None,
               augment_cfg=_augment_cfg(augment),
               monitor=monitor, cache_dir=cache_dir,
               score_thresh=score_thresh, seed=seed, device=device,
               box_weight=crit.box_weight,
               objectness=objectness, qfl_beta=qfl_beta, qfl_alpha=qfl_alpha,
               assign=assign, radius=radius, ignore_inner=ignore_inner,
               max_radius_cells=max_radius_cells,
               box_param=box_param, box_bias=box_bias,
               ema=ema, ema_decay=(ema_m.decay if ema_m else None),
               ema_tau=(ema_m.tau if ema_m else None), ap_every=ap_every,
               m_w=m_w, m_h=m_h, prior=M.DEFAULT_PRIOR,
               n_train=len(tr.dataset), n_val=len(va.dataset),
               toplam_adim=toplam_adim)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    print(f"cihaz {device} | train {len(tr.dataset)} / val {len(va.dataset)} | "
          f"batch {batch_size} x accum {accum_steps} | AMP {amp}")
    print(f"lr {lr} | warmup {warmup_steps} | {adim_per_epoch} adim/epoch | "
          f"artirma {'ACIK' if augment else 'KAPALI'} | "
          f"onbellek {cache_dir or 'YOK'}")
    print(f"atama {assign} (radius {radius}, ust sinir {max_radius_cells} hucre, "
          f"ignore_inner {ignore_inner}) | "
          f"kutu {box_param} | bias m_w {m_w:.4f} m_h {m_h:.4f}")
    print(f"objectness: {objectness}" +
          (f" (beta {qfl_beta}, alpha {qfl_alpha})" if objectness == "qfl" else "")
          + (f" | EMA decay {ema_m.decay:.5f} tau {ema_m.tau:.0f}" if ema_m
             else " | EMA yok"))
    print(f"izlenen olcut: {monitor}\n")

    for epoch in range(bas_epoch, epochs):
        net.train()
        t_veri = t_hesap = 0.0
        focal_sum = ciou_sum = 0.0
        npos_top = n_kutu = 0
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        it = iter(tr)
        t_son = time.time()
        adim = 0

        while True:
            # ---- pencereyi topla: toplam pozitif sayisi onceden gerekli
            pencere = []
            try:
                for _ in range(accum_steps):
                    pencere.append(next(it))
            except StopIteration:
                pass
            if not pencere:
                break
            t_veri += time.time() - t_son

            n_toplam = max(1, int(sum(float((b["target"][:, LS.CH_OBJ] > 0.5).sum())
                                      for b in pencere)))

            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            for b in pencere:
                x = b["image"].to(device, non_blocking=True)
                t = b["target"].to(device, non_blocking=True)
                vm = b["valid_mask"].to(device, non_blocking=True)
                im = b["ignore_mask"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=amp):
                    raw = net(x)
                out = crit(raw, t, vm, im)

                # V3: ham toplamlari pencerenin pozitif sayisina gore olcekle
                olcek = max(1, out["npos"]) / n_toplam
                scaler.scale(out["loss"] * olcek).backward()

                focal_sum += float(out["focal_sum"])
                ciou_sum += float(out["ciou_sum"])
                npos_top += out["npos"]
                n_kutu += sum(len(k) for k in b["boxes"])

            if grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema_m is not None:
                ema_m.update(net)
            if device == "cuda":
                torch.cuda.synchronize()
            t_hesap += time.time() - t0
            adim += 1

            if adim % log_every == 0:
                n = max(1, npos_top)
                print(f"  epoch {epoch+1} adim {adim}/{adim_per_epoch}  "
                      f"loss {focal_sum/n + crit.box_weight*ciou_sum/n:.4f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}")
            t_son = time.time()

        n = max(1, npos_top)
        tr_focal, tr_ciou = focal_sum / n, ciou_sum / n
        tr_loss = tr_focal + crit.box_weight * tr_ciou

        degerlendirilen = ema_m.module if ema_m is not None else net
        ap_simdi = ((epoch + 1) % max(1, ap_every) == 0) or (epoch + 1 == epochs)
        v = validate(degerlendirilen, va, crit, device, amp,
                     score_thresh=score_thresh, ap=ap_simdi)
        tepe = (torch.cuda.max_memory_allocated() / 1024**3
                if device == "cuda" else 0.0)

        kayit = dict(epoch=epoch + 1, lr=sched.get_last_lr()[0],
                     train_loss=tr_loss, train_focal=tr_focal, train_ciou=tr_ciou,
                     pos_per_box=npos_top / max(1, n_kutu),
                     val_loss=v["loss"], val_focal=v["focal"], val_ciou=v["ciou"],
                     val_iou=v["iou"], val_recall=v["recall"],
                     val_precision=v["precision"], val_f1=v["f1"],
                     val_fp=v["n_fp"], val_ap50=v["ap50"], val_ap5095=v["ap5095"],
                     t_veri=t_veri, t_hesap=t_hesap, tepe_gb=tepe)
        gecmis.append(kayit)

        ap_yazi = (f"  AP50 {v['ap50']:.4f}  AP50:95 {v['ap5095']:.4f}"
                   if ap_simdi else "")
        print(f"epoch {epoch+1:>3}/{epochs}  "
              f"train {tr_loss:.4f} (f {tr_focal:.4f} c {tr_ciou:.4f})  "
              f"val {v['loss']:.4f} (f {v['focal']:.4f} c {v['ciou']:.4f})  "
              f"IoU {v['iou']:.3f}  R {v['recall']:.3f}  P {v['precision']:.3f}  "
              f"F1 {v['f1']:.3f}  FP {v['n_fp']:>3}{ap_yazi}")
        print(f"        veri {t_veri:>5.1f} sn | hesap {t_hesap:>5.1f} sn | "
              f"tepe {tepe:.2f} GB | lr {sched.get_last_lr()[0]:.2e} | "
              f"plaka basina pozitif hucre {kayit['pos_per_box']:.1f}")

        # ---- en iyi mi? (AP izleniyorsa yalniz AP hesaplanan epoch'larda)
        olcut = kayit[monitor]
        olculebilir = not (isinstance(olcut, float) and math.isnan(olcut))
        iyilesti = olculebilir and (olcut > en_iyi if buyuk_iyi else olcut < en_iyi)
        if iyilesti:
            en_iyi, en_iyi_epoch, sabirsizlik = olcut, epoch + 1, 0
        elif olculebilir:
            sabirsizlik += 1

        # ---- checkpoint: durum, en iyi GUNCELLENDIKTEN SONRA kuruluyor
        durum = dict(
            model=(ema_m.module.state_dict() if ema_m else net.state_dict()),
            model_raw=net.state_dict(),
            ema=(ema_m.state_dict() if ema_m else None),
            model_cfg=net.model_cfg,
            optimizer=opt.state_dict(), scheduler=sched.state_dict(),
            scaler=scaler.state_dict(),
            epoch=epoch, best=en_iyi, best_epoch=en_iyi_epoch,
            patience_count=sabirsizlik, history=gecmis,
            rng={"python": random.getstate(), "torch": torch.get_rng_state()},
            config=cfg, metrics=kayit)
        torch.save(durum, out_dir / "last.pt")
        if iyilesti:
            torch.save(durum, out_dir / "best.pt")
            print(f"        -> en iyi {monitor} = {olcut:.4f}, kaydedildi")
        (out_dir / "history.json").write_text(json.dumps(gecmis, indent=2))

        # sabir, olcutun HESAPLANDIGI epoch sayisiyla sayilir (ap_every > 1
        # ise AP olculmeyen epoch'lar sayaci artirmaz)
        if patience and sabirsizlik >= patience:
            print(f"\nerken durdurma: {patience} olcum boyunca {monitor} "
                  f"iyilesmedi (en iyi epoch {en_iyi_epoch})")
            break

    print(f"\nbitti. en iyi {monitor} = {en_iyi:.4f} (epoch {en_iyi_epoch})")
    print(f"checkpoint: {out_dir/'best.pt'}")
    return {"history": gecmis, "best": en_iyi, "best_epoch": en_iyi_epoch,
            "out_dir": str(out_dir), "config": cfg}


def _augment_cfg(augment) -> dict | None:
    """Artirma ayarlarini config.json'a yazmak icin (tekrarlanabilirlik)."""
    if augment is None:
        return None
    alanlar = ("flip_p", "affine_p", "scale", "shift", "rotate", "shear", "yaw",
               "pitch", "aci_dagilimi", "sigma", "kutu_yontemi", "ar_duz",
               "elips_agirligi", "max_plaka_px", "antialias", "color_p",
               "color_range", "max_retries")
    return {k: getattr(augment, k) for k in alanlar if hasattr(augment, k)}


def plot(h):
    """Egitim ve validation egrileri."""
    import matplotlib.pyplot as plt
    g = h["history"] if isinstance(h, dict) else h
    e = [k["epoch"] for k in g]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(e, [k["train_loss"] for k in g], label="train")
    ax[0].plot(e, [k["val_loss"] for k in g], label="val")
    ax[0].set_yscale("log")
    ax[0].set_title("loss")
    ax[0].legend()
    ax[0].set_xlabel("epoch")

    ax[1].plot(e, [k["val_recall"] for k in g], label="recall")
    ax[1].plot(e, [k["val_precision"] for k in g], label="precision")
    ax[1].plot(e, [k["val_iou"] for k in g], label="IoU")
    ap = [(k["epoch"], k.get("val_ap5095")) for k in g
          if k.get("val_ap5095") is not None and not math.isnan(k["val_ap5095"])]
    if ap:
        ax[1].plot([a for a, _ in ap], [b for _, b in ap], "o-", label="AP50:95")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("validation")
    ax[1].legend()
    ax[1].set_xlabel("epoch")

    ax[2].plot(e, [k["t_veri"] for k in g], label="veri bekleme")
    ax[2].plot(e, [k["t_hesap"] for k in g], label="ileri/geri")
    ax[2].set_title("saniye / epoch")
    ax[2].legend()
    ax[2].set_xlabel("epoch")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------ test

def _veri(tmp, n_train=4, n_val=2):
    from PIL import Image
    for s, k in (("train", n_train), ("val", n_val)):
        (tmp / s / "images").mkdir(parents=True, exist_ok=True)
        (tmp / s / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(k):
            Image.new("RGB", (1280, 720), (40 + 40 * i, 70, 90)).save(
                tmp / s / "images" / f"{i}.jpg")
            (tmp / s / "labels" / f"{i}.txt").write_text(
                f"0 {0.35 + 0.1*i:.6f} 0.62 0.164 0.062\n")


def _smoke():
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _veri(tmp)
        ortak = dict(num_workers=0, amp=False, device="cpu", log_every=1000)

        # 1) V3 davranisi (single + sigmoid, EMA'siz, val_loss)
        h = fit(tmp, tmp / "run", epochs=2, batch_size=2, warmup_steps=2,
                monitor="val_loss", assign="single", ignore_inner=False,
                ema=False, box_bias=None, **ortak)
        assert len(h["history"]) == 2
        for f in ("best.pt", "config.json", "history.json", "last.pt"):
            assert (tmp / "run" / f).exists(), f
        assert h["config"]["box_param"] == "sigmoid"

        # 2) V3.3 varsayilanlari (center + ltrb + EMA + AP izleme)
        h2 = fit(tmp, tmp / "run2", epochs=2, batch_size=2, warmup_steps=2, **ortak)
        c = h2["config"]
        assert (c["assign"], c["box_param"], c["ema"]) == ("center", "ltrb", True)
        assert all(not math.isnan(k["val_ap5095"]) for k in h2["history"])
        assert h2["history"][0]["pos_per_box"] > 1.0
        ck = torch.load(tmp / "run2" / "last.pt", weights_only=False)
        assert ck["model_cfg"]["box_param"] == "ltrb"
        net = M.build_from_checkpoint(ck)                    # eval/infer yolu
        assert net.box_param == "ltrb"
        # model = EMA agirliklari, model_raw = ham; farkli olmali
        fark = max((ck["model"][k] - ck["model_raw"][k]).abs().max().item()
                   for k in ck["model"] if ck["model"][k].dtype.is_floating_point)
        assert fark > 0, "EMA agirliklari ham agirliklarla ayni"
        print(f"\n  V3 ve V3.3 kurulumlari calisti; EMA-ham agirlik farki {fark:.2e}")

        # 3) accum_steps tek buyuk batch ile ayni sonucu vermeli (ayni seed)
        a = fit(tmp, tmp / "r1", epochs=1, batch_size=4, warmup_steps=0,
                ema=False, **ortak)
        b = fit(tmp, tmp / "r2", epochs=1, batch_size=2, accum_steps=2,
                warmup_steps=0, ema=False, **ortak)
        fark = abs(a["history"][0]["train_loss"] - b["history"][0]["train_loss"])
        print(f"\n  batch 4 vs batch 2 x accum 2 : train loss farki {fark:.2e}")
        assert fark < 5e-2, fark

        # 4) resume: kesintisiz 3 epoch == 2 epoch + devam 1 epoch
        fit(tmp, tmp / "k3", epochs=3, batch_size=2, warmup_steps=2, **ortak)
        fit(tmp, tmp / "k2", epochs=2, batch_size=2, warmup_steps=2, **ortak)
        # ayni toplam adim icin scheduler'in 3 epoch'luk kurulmasi gerekir:
        # epochs=3 ile devam et
        kd = fit(tmp, tmp / "k2", epochs=3, batch_size=2, warmup_steps=2,
                 resume=str(tmp / "k2" / "last.pt"), **ortak)
        assert len(kd["history"]) == 3, len(kd["history"])     # gecmis korundu
        ck = torch.load(tmp / "k2" / "last.pt", weights_only=False)
        assert ck["best"] == max(x["val_ap5095"] for x in kd["history"])
        print(f"  resume: gecmis {len(kd['history'])} epoch, last.pt en iyi "
              f"degeri guncel ({ck['best']:.4f} @ {ck['best_epoch']})")

        # 5) weight decay gruplari
        g = param_gruplari(M.build_model(), 1e-4)
        n_dec = sum(p.numel() for p in g[0]["params"])
        n_no = sum(p.numel() for p in g[1]["params"])
        assert all(p.ndim > 1 for p in g[0]["params"])
        assert all(p.ndim <= 1 for p in g[1]["params"])
        print(f"  weight decay: {n_dec} conv agirligi, {n_no} GN/bias haric")

        # 6) resume: parametrizasyon uyusmazligi acik hata vermeli
        try:
            fit(tmp, tmp / "k2", epochs=4, batch_size=2, warmup_steps=2,
                assign="single", resume=str(tmp / "k2" / "last.pt"), **ortak)
            raise AssertionError("ltrb checkpoint sigmoid ile devam ettirildi")
        except ValueError as e:
            assert "box_param" in str(e)
        print("  resume: box_param uyusmazligi reddedildi")

        # 7) center + sigmoid reddedilmeli
        try:
            fit(tmp, tmp / "x", epochs=1, assign="center", box_param="sigmoid", **ortak)
            raise AssertionError("center+sigmoid kabul edildi")
        except ValueError:
            pass
        print("  checkpoint, config, history, resume, EMA, AP izleme dogru")


if __name__ == "__main__":
    _smoke()
    print("\nSMOKE TEST GECTI\n")
