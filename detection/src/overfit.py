"""
overfit.py - Plaka Tespit Sistemi V3

Kucuk bir batch'e kasitli overfit deneyi (V3 bolum 11).

Amac iyi bir model elde etmek DEGIL. Hedef kodlamasi, cozumleme, model ve
loss zincirinin tutarli oldugunu kanitlamak. Model 8 goruntuyu ezberleyebi-
liyorsa bu dordu calisiyordur; ana egitimde loss dusmezse supheli listesi
optimizer, learning rate ve veriye daralir.

V3 kurallari:
  - ARTIRMASIZ. Artirma acikken ezberlenecek sabit hedef kalmaz ve test
    hicbir sey soylemez.
  - Basariyi yalniz loss ile olcme: tahmin kutulari, IoU ve yanlis
    pozitifler birlikte degerlendirilir.
  - Basarisizlikta yalniz mimariyi suclama: optimizer, ogrenme orani,
    baslatma ve loss da incelenir.
  - Guven ve NMS esikleri HENUZ SECILMEDI; burada parametre olarak gezilir,
    secim yapilmaz.

Kullanim (notebook):
    import overfit
    h = overfit.run(D, n_images=8, steps=300, lr=1e-3, device='cuda')
    overfit.draw(h)
"""

from __future__ import annotations

import time

import numpy as np
import torch

import dataset as DS
import letterbox as LB
import loss as LS
import model as M

__all__ = ["run", "nms", "evaluate", "draw"]


# ---------------------------------------------------------------------- NMS

def nms(boxes: torch.Tensor, scores: torch.Tensor,
        iou_thresh: float = 0.5) -> torch.Tensor:
    """Greedy NMS. boxes (N,4) [xc,yc,w,h] normalize. Tutulan indeksleri doner.

    torchvision'a bagimli olmamak icin elle yazildi; N burada kucuk.
    """
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)

    sira = scores.argsort(descending=True)
    tut = []
    while sira.numel() > 0:
        i = sira[0]
        tut.append(i.item())
        if sira.numel() == 1:
            break
        iou = LS.bbox_iou(boxes[sira[1:]], boxes[i].unsqueeze(0).expand(
            sira.numel() - 1, 4))
        sira = sira[1:][iou <= iou_thresh]
    return torch.tensor(tut, dtype=torch.long, device=boxes.device)


# --------------------------------------------------------------- degerlendirme

def _gt_listesi(gt_or_target, B):
    """Gercek kutular: liste (ornek["boxes"]) veya eski usul hedef tensoru.

    V3.3: tercih edilen ornek["boxes"] listesi. Hedef tensoru verilirse
    decode_target ile TEKILLESTIRILEREK cozulur (cok hucreli atamada ayni
    kutu birden fazla hucrede durur).
    """
    if isinstance(gt_or_target, (list, tuple)):
        return [torch.as_tensor(g, dtype=torch.float32).reshape(-1, 4)
                for g in gt_or_target]
    return [DS.decode_target(gt_or_target[b].detach().cpu())[0] for b in range(B)]


def evaluate(raw, target, valid_mask,
             score_thresh: float = 0.5,
             nms_thresh: float = 0.5,
             match_iou: float = 0.5,
             box_param: str = "sigmoid",
             topk: int = 300) -> dict:
    """Cikarim sirasi: ham cikti -> MASKE -> skor esigi -> NMS (V3 bolum 3).

    Eslestirme SKOR SIRASINA GORE ACGOZLU ve BIRE BIRDIR: her tahmin en fazla
    bir gercek kutuyla, her gercek kutu en fazla bir tahminle eslesir.

    Bu onemli, cunku "her gercek kutu icin en iyi tahmini bul" yaklasimi ayni
    tahmini iki gercek kutuya birden sayabiliyor. Ornek: iki plaka yan yana,
    tek bir tahmin ikisini birden sariyor ve her ikisiyle de IoU 0,56 --
    o tahmin iki TP uretir ve precision 2,0 gibi imkansiz bir deger cikar.
    Bu veri setinde plakalar birbirinden uzak oldugu icin pratikte
    tetiklenmedi (gozlenen en yuksek precision 0,992), ama sayim yanlisti.

    Not: ayni mantigin dogru hali eval.match icinde de var; orada ek olarak
    "yok sayilan" (ignore) gercek kutular da ele aliniyor.

    V3.3: target ornek["boxes"] listesi olmali (tensor de kabul edilir).
    box_param modelin parametrizasyonu. topk: NMS'e girecek aday ust siniri
    (egitimin basinda binlerce aday Python NMS'ini cok yavaslatir).

    Doner: her gercek kutu icin en iyi IoU, TP, FP sayilari.
    """
    B = raw.shape[0]
    dec = M.decode_predictions(raw, valid_mask=valid_mask,
                               score_thresh=score_thresh, box_param=box_param)
    gt_hepsi = _gt_listesi(target, B)

    iou_hepsi, n_gt, n_tp, n_fp, n_pred = [], 0, 0, 0, 0
    for b in range(B):
        skor, kutu = dec[b]
        if topk and skor.numel() > topk:
            k = torch.topk(skor, topk).indices
            skor, kutu = skor[k], kutu[k]
        if kutu.numel():
            tut = nms(kutu, skor, nms_thresh)
            skor, kutu = skor[tut], kutu[tut]
        n_pred += len(kutu)

        gt = gt_hepsi[b].to(raw.device)
        n_gt += len(gt)
        if len(gt) == 0:
            n_fp += len(kutu)
            continue
        if len(kutu) == 0:
            iou_hepsi.extend([0.0] * len(gt))
            continue

        # IoU matrisi: satir = tahmin, sutun = gercek kutu
        iou_mat = torch.stack([
            LS.bbox_iou(gt, kutu[i].unsqueeze(0).expand(len(gt), 4))
            for i in range(len(kutu))
        ])                                            # (P, G)

        # localizasyon kalitesi: her gercek kutunun gordugu en iyi IoU.
        # Eslestirmeden bagimsiz, cunku bu bir "ne kadar iyi yerlestirildi"
        # olcusu, "kac tane bulundu" olcusu degil.
        iou_hepsi.extend(iou_mat.max(dim=0).values.tolist())

        # skor sirasina gore bire bir eslestirme
        kullanildi = torch.zeros(len(gt), dtype=torch.bool,
                                 device=iou_mat.device)
        tp = 0
        for i in torch.argsort(skor, descending=True).tolist():
            satir = iou_mat[i].masked_fill(kullanildi, -1.0)
            j = int(satir.argmax())
            if float(satir[j]) >= match_iou:
                kullanildi[j] = True
                tp += 1
        n_tp += tp
        n_fp += len(kutu) - tp

    iou_hepsi = np.array(iou_hepsi) if iou_hepsi else np.zeros(0)
    return {
        "n_gt": n_gt, "n_pred": n_pred, "n_tp": n_tp, "n_fp": n_fp,
        "recall": n_tp / max(1, n_gt),
        "iou_mean": float(iou_hepsi.mean()) if len(iou_hepsi) else 0.0,
        "iou_min": float(iou_hepsi.min()) if len(iou_hepsi) else 0.0,
    }


# -------------------------------------------------------------------- deney

def run(root,
        n_images: int = 8,
        steps: int = 300,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        device: str | None = None,
        log_every: int = 25,
        score_thresh: float = 0.5,
        seed: int = 42,
        split: str = "train",
        assign: str = "single",
        radius: float = 0.5,
        ignore_inner: bool = False,
        max_radius_cells=(5.0, 2.0),
        box_param: str | None = None,
        objectness: str = "focal") -> dict:
    """Sabit bir batch'i tekrar tekrar gecirip ezberlemeye calisir.

    V3.3: assign/box_param ile cok hucreli kurulum da test edilir.
    box_param None ise assign'a gore secilir (single->sigmoid, center->ltrb).
    """
    box_param = box_param or ("ltrb" if assign == "center" else "sigmoid")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    # --- sabit batch. augment=None: V3 artirmasiz sart kosuyor.
    ds = DS.PlateDataset(root, split, augment=None, collision="error",
                         assign=assign, radius=radius, ignore_inner=ignore_inner,
                         max_radius_cells=max_radius_cells)
    idx = list(range(min(n_images, len(ds))))
    batch = DS.collate_fn([ds[i] for i in idx])
    x = batch["image"].to(device)
    t = batch["target"].to(device)
    vm = batch["valid_mask"].to(device)
    im = batch["ignore_mask"].to(device)
    gtk = batch["boxes"]

    npos = int(t[:, LS.CH_OBJ].sum())
    n_plaka = sum(len(k) for k in gtk)
    print(f"cihaz {device} | {len(idx)} goruntu | {n_plaka} plaka, "
          f"{npos} pozitif hucre | "
          f"gecerli hucre {int(vm.sum())}/{vm.numel()}")
    print(f"lr {lr} | {steps} adim | artirma KAPALI\n")

    net = M.build_model(device=device, box_param=box_param)
    crit = LS.DetectionLoss(box_param=box_param, objectness=objectness)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    gecmis = {"step": [], "loss": [], "focal": [], "ciou": [],
              "iou": [], "focal_pos": [], "focal_neg": []}
    t0 = time.time()
    net.train()

    print(f"{'adim':>5} {'loss':>9} {'focal':>8} {'ciou':>8} {'IoU':>6} "
          f"{'f_poz':>8} {'f_neg':>9}")
    for step in range(steps + 1):
        raw = net(x)
        out = crit(raw, t, vm, im)

        if step < steps:
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()

        if step % log_every == 0 or step == steps:
            for k, v in [("step", step), ("loss", out["loss"].item()),
                         ("focal", out["focal"].item()), ("ciou", out["ciou"].item()),
                         ("iou", out["mean_iou"].item()),
                         ("focal_pos", out["focal_pos"].item()),
                         ("focal_neg", out["focal_neg"].item())]:
                gecmis[k].append(v)
            print(f"{step:>5} {out['loss'].item():>9.4f} "
                  f"{out['focal'].item():>8.4f} {out['ciou'].item():>8.4f} "
                  f"{out['mean_iou'].item():>6.3f} "
                  f"{out['focal_pos'].item():>8.4f} "
                  f"{out['focal_neg'].item():>9.6f}")

    sure = time.time() - t0
    print(f"\n{steps} adim, {sure:.0f} sn  ({sure/max(1,steps)*1000:.0f} ms/adim)")

    # --- V3: basariyi loss ile degil, kutular ve yanlis pozitiflerle olc
    net.eval()
    with torch.no_grad():
        raw = net(x)
    print("\nskor esigine duyarlilik (NMS 0.5, eslesme IoU 0.5):")
    print(f"{'esik':>6} {'tahmin':>7} {'TP':>4} {'FP':>5} {'recall':>7} "
          f"{'IoU ort':>8} {'IoU min':>8}")
    duyarlilik = {}
    for th in (0.1, 0.25, 0.5, 0.75, 0.9):
        e = evaluate(raw, gtk, vm, score_thresh=th, box_param=box_param)
        duyarlilik[th] = e
        print(f"{th:>6.2f} {e['n_pred']:>7} {e['n_tp']:>4} {e['n_fp']:>5} "
              f"{e['recall']:>7.3f} {e['iou_mean']:>8.3f} {e['iou_min']:>8.3f}")

    son = duyarlilik[score_thresh]
    gecmis.update({"batch": batch, "raw": raw.detach().cpu(), "net": net,
                   "eval": son, "duyarlilik": duyarlilik, "ds": ds,
                   "idx": idx, "device": device})

    print("\n" + _teshis(gecmis, son))
    return gecmis


def _teshis(g, e) -> str:
    """V3: basarisizlikta yalniz mimariyi suclama. Belirtiye gore yon gosterir."""
    loss0, loss1 = g["loss"][0], g["loss"][-1]
    dusus = (loss0 - loss1) / max(1e-9, loss0)
    iou = g["iou"][-1]

    if dusus < 0.3:
        return ("TESHIS: loss anlamli dusmedi (%.0f%%). Once ogrenme orani ve "
                "optimizer'a bak; sonra gradyanin iki dala da ulastigini bir "
                "adim SONRASINDA dogrula. Mimari ilk suphe degil."
                % (100 * dusus))
    if iou < 0.5:
        return ("TESHIS: loss dustu ama IoU %.2f. Loss ile kutular celisiyor. "
                "Hedef kodlamasi ve cozumleme arasinda tutarsizlik olabilir: "
                "dataset.decode_target ile model.decode_predictions ayni "
                "formulu mu kullaniyor, kanal sirasi ayni mi?" % iou)
    if e["recall"] < 0.9:
        return ("TESHIS: kutular iyi (IoU %.2f) ama recall %.2f. Sorun "
                "objectness tarafinda: skor esigi cok yuksek olabilir ya da "
                "focal pozitif katkisi yeterince dusmemis (f_poz %.4f)."
                % (iou, e["recall"], g["focal_pos"][-1]))
    if e["n_fp"] > e["n_gt"]:
        return ("TESHIS: recall tamam ama %d yanlis pozitif var. Tek merkez "
                "atamasiyla komsu hucreler de yuksek skor ogrenmis olabilir; "
                "NMS esigi ve skor esigi birlikte incelenmeli." % e["n_fp"])
    return ("SONUC: ezberleme basarili. loss %.4f -> %.4f (%%%.0f dusus), "
            "IoU %.3f, recall %.2f, yanlis pozitif %d. Hedef kodlamasi, "
            "cozumleme, model ve loss zinciri tutarli."
            % (loss0, loss1, 100 * dusus, iou, e["recall"], e["n_fp"]))


# ------------------------------------------------------------------- cizim

def draw(g, score_thresh: float = 0.5, nms_thresh: float = 0.5, n: int = 6):
    """Kirmizi = tahmin, yesil = gercek. Loss grafigi ayrica cizilir."""
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt

    batch, raw = g["batch"], g["raw"]
    n = min(n, raw.shape[0])

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(g["step"], g["loss"], label="loss")
    ax[0].plot(g["step"], g["focal"], label="focal")
    ax[0].plot(g["step"], g["ciou"], label="ciou")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("adim")
    ax[0].legend()
    ax[0].set_title("loss bilesenleri")
    ax[1].plot(g["step"], g["iou"], color="tab:green")
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("adim")
    ax[1].set_title("ortalama IoU")
    plt.tight_layout()
    plt.show()

    dec = M.decode_predictions(raw, valid_mask=batch["valid_mask"],
                               score_thresh=score_thresh,
                               box_param=g["net"].box_param)
    satir = (n + 2) // 3
    fig, axes = plt.subplots(satir, 3, figsize=(16, 5.5 * satir))
    for i, axx in enumerate(np.atleast_1d(axes).ravel()[:n]):
        axx.imshow(batch["image"][i].permute(1, 2, 0).numpy())

        gt = batch["boxes"][i]
        for bx in LB.boxes_to_pixels(gt.numpy(), 960, 960):
            axx.add_patch(mp.Rectangle((bx[0], bx[1]), bx[2]-bx[0], bx[3]-bx[1],
                                       fill=False, ec="lime", lw=2.5))

        skor, kutu = dec[i]
        if kutu.numel():
            tut = nms(kutu, skor, nms_thresh)
            skor, kutu = skor[tut], kutu[tut]
            for s, bx in zip(skor.tolist(),
                             LB.boxes_to_pixels(kutu.cpu().numpy(), 960, 960)):
                axx.add_patch(mp.Rectangle((bx[0], bx[1]), bx[2]-bx[0],
                                           bx[3]-bx[1], fill=False,
                                           ec="red", lw=1.8))
                axx.text(bx[0], bx[1] - 4, f"{s:.2f}", color="red", fontsize=8)
        axx.set_title(f"{g['ds'].paths[g['idx'][i]].name}  "
                      f"tahmin {len(kutu)}", fontsize=9)
        axx.axis("off")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------ testler

def _smoke():
    """Kucuk ve hizli: kod yolu calisiyor mu."""
    import tempfile
    from pathlib import Path

    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for s in ("train",):
            (tmp / s / "images").mkdir(parents=True)
            (tmp / s / "labels").mkdir(parents=True)
            for i in range(2):
                Image.new("RGB", (1280, 720), (40 + 60 * i, 70, 90)).save(
                    tmp / s / "images" / f"{i}.jpg")
                (tmp / s / "labels" / f"{i}.txt").write_text(
                    f"0 {0.4 + 0.1*i:.6f} 0.62 0.164 0.062\n")

        g = run(tmp, n_images=2, steps=3, lr=1e-3, log_every=1, device="cpu")
        assert len(g["loss"]) == 4
        assert "eval" in g and "duyarlilik" in g

        # NMS: ayni kutudan iki tane -> bir tane kalmali
        kutu = torch.tensor([[.5, .5, .2, .05], [.505, .5, .2, .05],
                             [.9, .9, .05, .02]])
        skor = torch.tensor([.9, .8, .7])
        assert nms(kutu, skor, 0.5).tolist() == [0, 2]
        print("\n  NMS ve deney akisi calisiyor")


if __name__ == "__main__":
    _smoke()
    print("\nSMOKE TEST GECTI\n")
