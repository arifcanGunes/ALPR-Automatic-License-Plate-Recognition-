"""
eval.py - Plaka Tespit Sistemi V3

Degerlendirme: precision, recall, AP@0.5, AP@0.5:0.95 ve grup bazli analiz
(V3 bolum 12).

Cikarim sirasi her yerde ayni (V3 bolum 3):
    ham cikti -> valid_mask -> skor esigi -> top-k -> NMS

Neden grup bazli AP "ignore" mantigiyla: bir gruba (ornegin genis plakalar)
bakarken grup disindaki gercek kutular SILINMEZ, "yok sayilir" olarak
isaretlenir. Yok sayilan bir kutuyla eslesen tahmin ne TP ne FP olur; aksi
halde diger gruplarin dogru tespitleri bu grupta yanlis pozitif gorunur ve
AP yapay olarak duser. COCO'nun alan bazli AP'si de boyle calisir.

Grup degerlendirmesinde IKI secici var: biri gercek kutular icin (grup disi
kutular yok sayilir), biri tahminler icin (hicbir kutuyla eslesmemis ve grup
disi kalan tahminler yok sayilir, FP sayilmaz). Ikincisi olmadan grup AP'leri
sistematik olarak dusuk cikar; COCO'nun alan bazli AP'si de ayni iki adimi
uygular.

Butun eslestirmeler BIRE BIR: bir tahmin en fazla tek bir gercek kutuyu
bulunmus sayabilir. Grup recall'u ve ortalama IoU dahil, hepsi match()
uzerinden gider. "Her gercek kutu icin en iyi ortusme" diye bakmak iki
plakayi tek kutuyla bulunmus gosterip recall'u sisirir.

AP interpolasyonu: varsayilan "101" (COCO sozlesmesi). "all" ile VOC2010+
surekli interpolasyon da hesaplanabilir. Onemli olan V1 ve V3'un AYNI
fonksiyonla olculmesi.

Kullanim:
    import eval as EV
    r = EV.evaluate_checkpoint('.../best.pt', D, 'val')
    EV.rapor(r)
"""

from __future__ import annotations

import numpy as np
import torch

import dataset as DS
import letterbox as LB
import loss as LS
import model as M
from overfit import nms

__all__ = ["collect", "kayitlar_batch", "ap_ozet", "average_precision", "match", "iou_matrisi",
           "evaluate_split", "evaluate_checkpoint", "sweep", "rapor",
           "GENISLIK_GRUPLARI"]

# V3: receptive field 349 px; 233 px "1.5x kurali" esigi
GENISLIK_GRUPLARI = [("< 233 px", 0.0, 233.0),
                     ("233-349 px", 233.0, 349.0),
                     ("> 349 px", 349.0, 1e9)]

KUCUK_GRUPLARI = [("< 50 px", 0.0, 50.0),
                  ("50-100 px", 50.0, 100.0),
                  ("100-172 px", 100.0, 172.7),
                  ("> 172 px (medyan ustu)", 172.7, 1e9)]


# ------------------------------------------------------------------ toplama

def kayitlar_batch(raw, b, box_param: str = "sigmoid",
                   score_thresh: float = 1e-3, nms_thresh: float = 0.5,
                   topk: int = 300) -> list[dict]:
    """Bir batch'in HAM ciktisi -> degerlendirme kayitlari.

    collect() ve train.validate() ayni fonksiyonu kullanir; boylece egitim
    sirasindaki AP ile eval.py'nin AP'si birebir ayni zincirden gecer:
    maske -> skor esigi -> top-k -> NMS. Gercek kutular ornek["boxes"]'tan.
    """
    raw = raw.float()
    vm = b["valid_mask"].to(raw.device)
    dec = M.decode_predictions(raw, valid_mask=vm, score_thresh=score_thresh,
                               box_param=box_param)
    out = []
    for i, (skor, kutu) in enumerate(dec):
        if skor.numel() > topk:
            k = torch.topk(skor, topk).indices
            skor, kutu = skor[k], kutu[k]
        if kutu.numel():
            tut = nms(kutu, skor, nms_thresh)
            skor, kutu = skor[tut], kutu[tut]
        # V3.3: gercek kutular ornek["boxes"]'tan. Hedef tensorunden cozmek
        # cok hucreli atamada her plakayi hucre sayisi kadar cogaltirdi;
        # ayrica cakismada dusen kutular da sayilmazdi.
        gt = torch.as_tensor(b["boxes"][i], dtype=torch.float32).reshape(-1, 4)
        meta = {k: int(v[i]) for k, v in b["meta"].items()}
        out.append({
            "scores": skor.detach().cpu().numpy(),
            "boxes": kutu.detach().cpu().numpy(),
            "gt": gt.numpy(),
            "meta": meta,
            "index": int(b["index"][i]),
            "yon": _yon(meta),
        })
    return out


@torch.no_grad()
def collect(net, loader, device: str = "cuda", amp: bool = True,
            score_thresh: float = 1e-3, nms_thresh: float = 0.5,
            topk: int = 300) -> list[dict]:
    """Bir split'in tahminlerini ve gercek kutularini toplar.

    score_thresh burada COK DUSUK tutulur: AP butun esikleri tarar, erken
    kesmek egrinin dusuk guvenli kuyrugunu yok eder ve AP'yi yanlis gosterir.
    topk, NMS'e girecek aday sayisini sinirlar (egitilmemis modelde 10.800
    hucrenin hepsi esigi gecebilir).
    """
    net.eval()
    out = []
    bp = getattr(net, "box_param", "sigmoid")
    for b in loader:
        x = b["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp and device == "cuda"):
            raw = net(x)
        out.extend(kayitlar_batch(raw, b, bp, score_thresh, nms_thresh, topk))
    return out


def ap_ozet(kayitlar, interp: str = "101") -> dict:
    """Yalniz genel AP@0.5 ve AP@0.5:0.95 (egitim sirasinda ucuz izleme)."""
    g = _ap_seti(kayitlar, None, None, interp)
    return {"AP50": g["AP50"], "AP5095": g["AP5095"], "n_gt": g["n_gt"]}


def _yon(meta: dict) -> str:
    if meta["left"] == 0 and meta["top"] == 0:
        return "kare"
    return "dikey" if meta["left"] > 0 else "yatay"


# ----------------------------------------------------------------- eslesme

def iou_matrisi(boxes, gt) -> np.ndarray:
    """(N,4) tahmin x (M,4) gercek -> (N,M) IoU. Tamamen numpy.

    Kutular [xc,yc,w,h]. loss.bbox_iou ile ayni formul, ayni epsilon;
    fark sadece hepsinin tek seferde hesaplanmasi.

    Neden torch degil: eslestirme tahmin basina bir cagri yapiyordu ve
    her torch cagrisinin ~15 us sabit maliyeti var. Goruntu basina 300
    aday, 10 IoU esigi, 11 grup ve 3 checkpoint ile bu milyonlarca
    cagri demekti; AP hesabi collect'ten uzun suruyordu.
    """
    n, m = len(boxes), len(gt)
    if n == 0 or m == 0:
        return np.zeros((n, m), np.float32)
    p = np.asarray(boxes, np.float32)
    g = np.asarray(gt, np.float32)
    px0 = (p[:, 0] - p[:, 2] / 2)[:, None]
    px1 = (p[:, 0] + p[:, 2] / 2)[:, None]
    py0 = (p[:, 1] - p[:, 3] / 2)[:, None]
    py1 = (p[:, 1] + p[:, 3] / 2)[:, None]
    gx0 = (g[:, 0] - g[:, 2] / 2)[None, :]
    gx1 = (g[:, 0] + g[:, 2] / 2)[None, :]
    gy0 = (g[:, 1] - g[:, 3] / 2)[None, :]
    gy1 = (g[:, 1] + g[:, 3] / 2)[None, :]
    iw = np.clip(np.minimum(px1, gx1) - np.maximum(px0, gx0), 0, None)
    ih = np.clip(np.minimum(py1, gy1) - np.maximum(py0, gy0), 0, None)
    inter = iw * ih
    union = (p[:, 2] * p[:, 3])[:, None] + (g[:, 2] * g[:, 3])[None, :] - inter
    return (inter / (union + 1e-7)).astype(np.float32)


def _kayit_iou(k) -> tuple[np.ndarray, np.ndarray]:
    """Bir kaydin IoU matrisi ve skor sirasi; kayitta onbelleklenir.

    Ayni kayit 10 IoU esigi x 11 grup icin tekrar tekrar eslestiriliyor;
    matris her seferinde ayni, bir kez hesaplanmasi yeterli.
    """
    if "_iou" not in k:
        k["_iou"] = iou_matrisi(k["boxes"], k["gt"])
        k["_sira"] = np.argsort(-np.asarray(k["scores"]))
    return k["_iou"], k["_sira"]


def match(scores, boxes, gt, iou_thresh: float, ignore=None,
          iou=None, sira=None, ayrinti: bool = False):
    """Skora gore acgozlu eslestirme. Her gercek kutu en fazla bir kez eslesir.

    ignore : (M,) bool; True olan gercek kutular "yok sayilir". Yok sayilan
             bir kutuyla eslesen tahmin ne TP ne FP olur.
    iou    : (N,M) onceden hesaplanmis IoU matrisi (istege bagli).
    sira   : skora gore azalan indis dizisi (istege bagli).
    ayrinti: True ise hangi gercek kutunun bulundugu da doner.

    Doner: (tp (N,) bool, yoksay (N,) bool)
           ayrinti=True ise ayrica (bulundu (M,) bool, hedef (N,) int).
           hedef[i] = i'inci tahminin eslestigi gercek kutu, yoksa -1.

    BIRE BIR olmasi sart: bir tahmin birden fazla gercek kutuyu "bulundu"
    gosterirse recall sisirilir. Grup recall'u de bu yuzden buradan gecer.
    """
    n, m = len(scores), len(gt)
    tp = np.zeros(n, bool)
    yoksay = np.zeros(n, bool)
    bulundu = np.zeros(m, bool)
    hedef = np.full(n, -1, int)
    if n == 0 or m == 0:
        return (tp, yoksay, bulundu, hedef) if ayrinti else (tp, yoksay)

    ignore = np.zeros(m, bool) if ignore is None else np.asarray(ignore, bool)
    kullanildi = np.zeros(m, bool)

    if iou is None:
        iou = iou_matrisi(boxes, gt)
    if sira is None:
        sira = np.argsort(-np.asarray(scores))

    for i in sira:
        satir = iou[i].copy()
        satir[kullanildi] = -1.0
        # once grup icindekileri tercih et, sonra yok sayilanlari
        aday = np.where(~ignore, satir, -1.0)
        j = int(aday.argmax())
        if aday[j] >= iou_thresh:
            tp[i] = True
            kullanildi[j] = True
            hedef[i] = j
            bulundu[j] = True
            continue
        aday2 = np.where(ignore, satir, -1.0)
        j2 = int(aday2.argmax())
        if aday2[j2] >= iou_thresh:
            yoksay[i] = True
            kullanildi[j2] = True
            hedef[i] = j2
    return (tp, yoksay, bulundu, hedef) if ayrinti else (tp, yoksay)


def average_precision(scores, tp, n_gt: int, interp: str = "101") -> float:
    """Precision-recall egrisinin altindaki alan.

    interp="101" : COCO sozlesmesi, 0'dan 1'e 101 esit aralikli recall
    interp="all" : VOC2010+ surekli interpolasyon
    """
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0

    sira = np.argsort(-np.asarray(scores))
    t = np.asarray(tp, bool)[sira]
    ctp = np.cumsum(t)
    cfp = np.cumsum(~t)
    rec = ctp / n_gt
    prec = ctp / np.maximum(1e-12, ctp + cfp)

    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):          # precision zarfi
        mpre[i] = max(mpre[i], mpre[i + 1])

    if interp == "101":
        q = np.linspace(0, 1, 101)
        idx = np.searchsorted(mrec, q, side="left")
        return float(mpre[np.minimum(idx, len(mpre) - 1)].mean())

    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


# ------------------------------------------------------------ degerlendirme

def _ap_seti(kayitlar, secici=None, tahmin_secici=None,
             interp: str = "101") -> dict:
    """Bir kutu alt kumesi icin AP@0.5 ve AP@0.5:0.95.

    secici(gt_box, kayit) -> bool
        True olan GERCEK kutular gruba dahil, digerleri yok sayilir
        (silinmez).
    tahmin_secici(pred_box, kayit) -> bool
        True olan TAHMINLER gruba dahil. Hicbir kutuyla eslesmemis ve grup
        disinda kalan tahminler yok sayilir, FP sayilmaz.

    Ikinci seciciyi COCO da yapar (alan bazli AP'de menzil disi eslesmemis
    tespitler ignore'a alinir). Olmadan grup AP'leri sistematik olarak
    dusuk cikar: baska bir grubun plakasina atilan bos tahmin bu grupta
    yanlis pozitif gorunur.
    """
    # ignore maskeleri ve IoU matrisleri esiklerden bagimsiz: bir kez
    maskeler, disarda = [], []
    for k in kayitlar:
        gt = k["gt"]
        if secici is not None and len(gt):
            ign = np.array([not secici(g, k) for g in gt], bool)
        else:
            ign = np.zeros(len(gt), bool)
        maskeler.append(ign)

        kutular = np.asarray(k["boxes"])
        if tahmin_secici is not None and len(kutular):
            disarda.append(np.array([not tahmin_secici(b, k) for b in kutular],
                                    bool))
        else:
            disarda.append(np.zeros(len(kutular), bool))
        _kayit_iou(k)
    n_gt = int(sum((~ign).sum() for ign in maskeler))

    esikler = np.arange(0.5, 0.96, 0.05)
    ap = {}
    for th in esikler:
        skor_hepsi, tp_hepsi = [], []
        for k, ign, dis in zip(kayitlar, maskeler, disarda):
            tp, yoksay = match(k["scores"], k["boxes"], k["gt"], float(th),
                               ign, iou=k["_iou"], sira=k["_sira"])
            # eslesmemis ve grup disi tahminler: ne TP ne FP
            yoksay = yoksay | (~tp & ~yoksay & dis)
            tut = ~yoksay
            skor_hepsi.append(np.asarray(k["scores"])[tut])
            tp_hepsi.append(tp[tut])
        s = np.concatenate(skor_hepsi) if skor_hepsi else np.zeros(0)
        t = np.concatenate(tp_hepsi) if tp_hepsi else np.zeros(0, bool)
        ap[round(float(th), 2)] = average_precision(s, t, n_gt, interp)
    gecerli = [v for v in ap.values() if not np.isnan(v)]
    return {
        "AP50": ap[0.5],
        "AP5095": float(np.mean(gecerli)) if gecerli else float("nan"),
        "per_iou": ap,
        "n_gt": n_gt,
    }


def pr_noktasi(kayitlar, score_thresh: float, iou_thresh: float = 0.5) -> dict:
    """Belirli bir skor esiginde precision/recall/F1."""
    tp = fp = n_gt = n_pred = 0
    iou_toplam, n_eslesen = 0.0, 0
    for k in kayitlar:
        tut = np.asarray(k["scores"]) >= score_thresh
        s, b = np.asarray(k["scores"])[tut], np.asarray(k["boxes"])[tut]
        n_pred += len(s)
        n_gt += len(k["gt"])
        # tam matris onbellekte; esik altindaki satirlari atmak yeterli
        iou_tam, _ = _kayit_iou(k)
        alt = iou_tam[tut] if iou_tam.size else iou_tam.reshape(0, len(k["gt"]))
        t, _, _, hedef = match(s, b, k["gt"], iou_thresh, iou=alt, ayrinti=True)
        tp += int(t.sum())
        fp += int((~t).sum())
        # ortalama IoU: TP'lerin ESLESTIGI kutuyla ortusmesi.
        # "her gercek kutunun en iyisi" demek farkli bir eslestirme
        # mantigi olurdu; ayni satirdaki tp/fp ile tutarsiz dusuyordu.
        esl = np.where(t)[0]
        if len(esl):
            iou_toplam += float(alt[esl, hedef[esl]].sum())
            n_eslesen += int(len(esl))
    R = tp / max(1, n_gt)
    P = tp / max(1, n_pred)
    return {"thresh": score_thresh, "tp": tp, "fp": fp, "n_gt": n_gt,
            "n_pred": n_pred, "recall": R, "precision": P,
            "f1": 2 * P * R / max(1e-12, P + R),
            "iou": iou_toplam / max(1, n_eslesen)}


def sweep(kayitlar, esikler=None, iou_thresh: float = 0.5) -> list[dict]:
    esikler = esikler or [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
                          0.40, 0.50, 0.70]
    return [pr_noktasi(kayitlar, float(t), iou_thresh) for t in esikler]


def evaluate_split(net, loader, device="cuda", amp=True,
                   nms_thresh: float = 0.5, interp: str = "101") -> dict:
    kayitlar = collect(net, loader, device=device, amp=amp,
                       nms_thresh=nms_thresh)

    genel = _ap_seti(kayitlar, None, None, interp)
    tarama = sweep(kayitlar, iou_thresh=0.5)
    en_iyi = max(tarama, key=lambda r: r["f1"])

    # Grup secicileri: biri gercek kutular icin, biri tahminler icin.
    # Genislik gruplarinda tahmin kendi genisligine gore gruplanir;
    # yon gruplarinda butun goruntu zaten tek bir gruba ait.
    def _aralik(lo, hi):
        return (lambda g, k, lo=lo, hi=hi: lo <= g[2] * LB.CANVAS < hi,
                lambda b, k, lo=lo, hi=hi: lo <= b[2] * LB.CANVAS < hi)

    gruplar = {"genislik": {}, "kucuk": {}, "yon": {}}
    for ad, lo, hi in GENISLIK_GRUPLARI:
        sg, st = _aralik(lo, hi)
        gruplar["genislik"][ad] = _ap_seti(kayitlar, sg, st, interp)
    for ad, lo, hi in KUCUK_GRUPLARI:
        sg, st = _aralik(lo, hi)
        gruplar["kucuk"][ad] = _ap_seti(kayitlar, sg, st, interp)
    for ad in ("dikey", "yatay", "kare"):
        gruplar["yon"][ad] = _ap_seti(
            kayitlar,
            lambda g, k, ad=ad: k["yon"] == ad,
            lambda b, k, ad=ad: k["yon"] == ad,
            interp)

    # Grup bazli recall, en iyi F1 esiginde.
    # match() uzerinden gidiyor: bir tahmin yalnizca TEK bir gercek kutuyu
    # bulunmus sayabilir. Gercek kutu basina "en iyi ortusme" bakmak iki
    # plakayi tek kutuyla bulunmus gosterip recall'u sisiriyordu.
    grup_recall = {}
    for etiket, liste in (("genislik", GENISLIK_GRUPLARI),
                          ("kucuk", KUCUK_GRUPLARI)):
        grup_recall[etiket] = {}
        for ad, lo, hi in liste:
            n = kac = 0
            for k in kayitlar:
                gt = k["gt"]
                if not len(gt):
                    continue
                icinde = np.array([lo <= g[2] * LB.CANVAS < hi for g in gt], bool)
                if not icinde.any():
                    continue
                tut = np.asarray(k["scores"]) >= en_iyi["thresh"]
                iou_tam, _ = _kayit_iou(k)
                alt = iou_tam[tut] if iou_tam.size else iou_tam.reshape(0, len(gt))
                _, _, bulundu, _ = match(np.asarray(k["scores"])[tut],
                                         np.asarray(k["boxes"])[tut],
                                         gt, 0.5, ignore=~icinde,
                                         iou=alt, ayrinti=True)
                n += int(icinde.sum())
                kac += int((icinde & ~bulundu).sum())
            grup_recall[etiket][ad] = {"n": n, "kacan": kac,
                                       "recall": 1 - kac / max(1, n)}

    return {"genel": genel, "tarama": tarama, "en_iyi": en_iyi,
            "gruplar": gruplar, "grup_recall": grup_recall,
            "kayitlar": kayitlar, "interp": interp, "nms_thresh": nms_thresh}


def evaluate_checkpoint(ckpt, root, split="val", batch_size=8, num_workers=2,
                        device=None, amp=True, nms_thresh=0.5,
                        interp="101") -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    net = M.build_from_checkpoint(ck, device=device)   # dogru box_param ile
    loader = DS.build_dataloaders(root, batch_size=batch_size,
                                  num_workers=num_workers,
                                  splits=(split,))[split]
    r = evaluate_split(net, loader, device=device, amp=amp,
                       nms_thresh=nms_thresh, interp=interp)
    r["checkpoint"] = str(ckpt)
    r["epoch"] = ck.get("epoch", -1) + 1
    r["split"] = split
    return r


# ------------------------------------------------------------------ rapor

def rapor(r: dict):
    g = r["genel"]
    print(f"split {r.get('split','?')} | checkpoint epoch {r.get('epoch','?')} "
          f"| NMS {r['nms_thresh']} | AP interp {r['interp']}")
    print(f"\nAP@0.5      {g['AP50']:.4f}")
    print(f"AP@0.5:0.95 {g['AP5095']:.4f}   ({g['n_gt']} kutu)")

    print(f"\n{'esik':>6} {'tahmin':>7} {'TP':>5} {'FP':>5} {'recall':>7} "
          f"{'prec':>7} {'F1':>7} {'IoU':>7}")
    for s in r["tarama"]:
        yildiz = " *" if s is r["en_iyi"] else ""
        print(f"{s['thresh']:>6.2f} {s['n_pred']:>7} {s['tp']:>5} {s['fp']:>5} "
              f"{s['recall']:>7.3f} {s['precision']:>7.3f} {s['f1']:>7.3f} "
              f"{s['iou']:>7.3f}{yildiz}")
    e = r["en_iyi"]
    print(f"en iyi F1 {e['f1']:.3f} @ esik {e['thresh']:.2f} "
          f"(recall {e['recall']:.3f}, precision {e['precision']:.3f})")

    for baslik, anahtar in (("Plaka genisligi (receptive field testi)", "genislik"),
                            ("Kucuk plakalar", "kucuk"),
                            ("Goruntu yonu", "yon")):
        print(f"\n--- {baslik}")
        print(f"{'grup':>24} {'kutu':>6} {'AP50':>8} {'AP50:95':>9} "
              f"{'recall':>8} {'kacan':>6}")
        for ad, v in r["gruplar"][anahtar].items():
            rc = r["grup_recall"].get(anahtar, {}).get(ad)
            rec = f"{rc['recall']:>8.3f}" if rc else " " * 8
            kac = f"{rc['kacan']:>6}" if rc else " " * 6
            ap50 = "     nan" if np.isnan(v["AP50"]) else f"{v['AP50']:>8.4f}"
            ap95 = "      nan" if np.isnan(v["AP5095"]) else f"{v['AP5095']:>9.4f}"
            print(f"{ad:>24} {v['n_gt']:>6} {ap50} {ap95} {rec} {kac}")


def plot_pr(r: dict, iou_thresh: float = 0.5):
    import matplotlib.pyplot as plt
    k = r["kayitlar"]
    s = np.concatenate([x["scores"] for x in k]) if k else np.zeros(0)
    t = []
    for x in k:
        tp, _ = match(x["scores"], x["boxes"], x["gt"], iou_thresh)
        t.append(tp)
    t = np.concatenate(t) if t else np.zeros(0, bool)
    n_gt = sum(len(x["gt"]) for x in k)

    sira = np.argsort(-s)
    tt = t[sira]
    rec = np.cumsum(tt) / max(1, n_gt)
    prec = np.cumsum(tt) / np.maximum(1, np.arange(1, len(tt) + 1))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(rec, prec)
    ax[0].set_xlabel("recall")
    ax[0].set_ylabel("precision")
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(0, 1.02)
    ax[0].set_title(f"PR egrisi @ IoU {iou_thresh}  "
                    f"AP {r['genel']['AP50']:.3f}")
    ax[0].grid(alpha=.3)

    th = [x["thresh"] for x in r["tarama"]]
    ax[1].plot(th, [x["recall"] for x in r["tarama"]], label="recall")
    ax[1].plot(th, [x["precision"] for x in r["tarama"]], label="precision")
    ax[1].plot(th, [x["f1"] for x in r["tarama"]], label="F1")
    ax[1].axvline(r["en_iyi"]["thresh"], ls="--", c="gray", lw=1)
    ax[1].set_xlabel("skor esigi")
    ax[1].set_ylim(0, 1.02)
    ax[1].legend()
    ax[1].grid(alpha=.3)
    ax[1].set_title("esik taramasi")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------ testler

def _test_ap_bilinen():
    """3 tahmin, 2 gercek: TP(0.9), FP(0.8), TP(0.7).

    rank1 P=1.000 R=0.5 | rank2 P=0.500 R=0.5 | rank3 P=0.667 R=1.0
    all  : 0.5*1.0 + 0.5*0.667 = 0.8333
    101  : (51*1.0 + 50*0.667)/101 = 0.8350
    """
    s = np.array([0.9, 0.8, 0.7])
    t = np.array([True, False, True])
    a = average_precision(s, t, 2, "all")
    b = average_precision(s, t, 2, "101")
    assert abs(a - 0.83333) < 1e-4, a
    assert abs(b - 0.83498) < 1e-4, b
    assert average_precision(s, np.ones(3, bool), 3, "101") == 1.0
    assert average_precision(s, np.zeros(3, bool), 2, "101") == 0.0
    print(f"  AP all {a:.5f} (0.83333)   AP 101 {b:.5f} (0.83498)")


def _test_eslesme():
    gt = np.array([[0.3, 0.5, 0.16, 0.035],
                   [0.7, 0.5, 0.16, 0.035]], np.float32)
    # 1: birinciyle tam eslesme, 2: hicbiriyle, 3: ikinciyle
    pr = np.array([[0.3, 0.5, 0.16, 0.035],
                   [0.1, 0.1, 0.05, 0.02],
                   [0.7, 0.5, 0.15, 0.034]], np.float32)
    sc = np.array([0.9, 0.8, 0.7])
    tp, ign = match(sc, pr, gt, 0.5)
    assert tp.tolist() == [True, False, True], tp
    assert not ign.any()

    # ayni gercek kutuya iki tahmin: ikincisi FP olmali
    pr2 = np.array([[0.3, 0.5, 0.16, 0.035]] * 2, np.float32)
    tp2, _ = match(np.array([0.9, 0.8]), pr2, gt[:1], 0.5)
    assert tp2.tolist() == [True, False]

    # ignore: ikinci gercek kutu yok sayilir -> onunla eslesen tahmin yoksayilir
    tp3, ign3 = match(sc, pr, gt, 0.5, ignore=np.array([False, True]))
    assert tp3.tolist() == [True, False, False]
    assert ign3.tolist() == [False, False, True]

    # hazir matris verilince ayni sonuc cikmali
    m = iou_matrisi(pr, gt)
    tp4, ign4 = match(sc, pr, gt, 0.5, iou=m)
    assert tp4.tolist() == tp.tolist() and ign4.tolist() == ign.tolist()
    print("  eslesme: acgozlu, tek kullanim, ignore ve hazir matris dogru")


def _test_iou_matrisi():
    """Toplu IoU: elle hesapla ve loss.bbox_iou ile ayni mi."""
    a = np.array([[0.5, 0.5, 0.2, 0.1],
                  [0.9, 0.9, 0.05, 0.02]], np.float32)
    b = np.array([[0.5, 0.5, 0.2, 0.1],
                  [0.6, 0.5, 0.2, 0.1]], np.float32)
    m = iou_matrisi(a, b)
    assert abs(m[0, 0] - 1.0) < 1e-5, m[0, 0]
    assert abs(m[0, 1] - 1 / 3) < 1e-4, m[0, 1]
    assert m[1, 0] == 0.0 and m[1, 1] == 0.0

    for i in range(len(a)):
        for j in range(len(b)):
            ref = float(LS.bbox_iou(torch.as_tensor(a[i:i + 1]),
                                    torch.as_tensor(b[j:j + 1])))
            assert abs(ref - m[i, j]) < 1e-5, (i, j, ref, m[i, j])
    print(f"  iou_matrisi: elle ve loss.bbox_iou ile birebir ({m.shape})")


def _test_bire_bir_recall():
    """Tek tahmin iki plakayi birden 'bulundu' gosteremez."""
    gt = np.array([[0.45, 0.5, 0.20, 0.10],
                   [0.55, 0.5, 0.20, 0.10]], np.float32)
    pr = np.array([[0.50, 0.5, 0.30, 0.10]], np.float32)   # ikisini de kapsar
    m = iou_matrisi(pr, gt)
    assert m.min() > 0.5, m          # ikisiyle de esik ustu ortusuyor
    _, _, bulundu, hedef = match(np.array([0.9]), pr, gt, 0.5, ayrinti=True)
    assert bulundu.sum() == 1, bulundu
    assert hedef[0] in (0, 1)
    print(f"  tek tahmin iki kutuyla IoU {m[0,0]:.3f}/{m[0,1]:.3f}; "
          f"bulunan kutu sayisi {int(bulundu.sum())} (2 degil)")


def _test_tahmin_ignore():
    """Grup disi, eslesmemis tahmin o grupta FP sayilmamali."""
    kayitlar = [{
        "scores": np.array([0.95, 0.90]),
        "boxes": np.array([[0.7, 0.3, 0.40, 0.085],    # genis, hicbiriyle eslesmez
                           [0.3, 0.5, 0.05, 0.011]],   # kucuk plakayi tam bulur
                          np.float32),
        "gt": np.array([[0.3, 0.5, 0.05, 0.011],       # 48 px
                        [0.7, 0.5, 0.40, 0.085]],      # 384 px
                       np.float32),
        "meta": {}, "index": 0, "yon": "kare",
    }]
    sg = lambda g, k: g[2] * LB.CANVAS < 233
    st = lambda b, k: b[2] * LB.CANVAS < 233

    yamali = _ap_seti(kayitlar, sg, st)
    hamm = _ap_seti(kayitlar, sg, None)
    assert yamali["n_gt"] == 1
    assert abs(yamali["AP50"] - 1.0) < 1e-6, yamali["AP50"]
    assert hamm["AP50"] < 0.6, hamm["AP50"]      # yama olmadan sisen FP
    print(f"  kucuk grup AP50: tahmin-ignore ile {yamali['AP50']:.4f}, "
          f"olmadan {hamm['AP50']:.4f}")


def _test_ortalama_iou():
    """IoU sutunu TP'lerin eslestigi kutuya gore, 'her gercegin en iyisi' degil."""
    kayitlar = [{
        "scores": np.array([0.9, 0.8]),
        "boxes": np.array([[0.45, 0.5, 0.20, 0.10],
                           [0.55, 0.5, 0.20, 0.10]], np.float32),
        "gt": np.array([[0.45, 0.5, 0.20, 0.10],
                        [0.55, 0.5, 0.20, 0.10]], np.float32),
        "meta": {}, "index": 0, "yon": "kare",
    }]
    n = pr_noktasi(kayitlar, 0.1)
    assert n["tp"] == 2 and n["fp"] == 0, n
    assert abs(n["iou"] - 1.0) < 1e-5, n["iou"]
    print(f"  iki tam eslesme: TP {n['tp']}, FP {n['fp']}, IoU {n['iou']:.4f}")


def _test_grup_ignore():
    """Grup disindaki dogru tespitler FP sayilmamali."""
    kayitlar = [{
        "scores": np.array([0.9, 0.8]),
        "boxes": np.array([[0.3, 0.5, 0.05, 0.011],
                           [0.7, 0.5, 0.40, 0.085]], np.float32),
        "gt": np.array([[0.3, 0.5, 0.05, 0.011],
                        [0.7, 0.5, 0.40, 0.085]], np.float32),
        "meta": {}, "index": 0, "yon": "kare",
    }]
    kucuk = _ap_seti(kayitlar, lambda g, k: g[2] * 960 < 233)
    buyuk = _ap_seti(kayitlar, lambda g, k: g[2] * 960 >= 233)
    assert kucuk["n_gt"] == 1 and buyuk["n_gt"] == 1
    assert abs(kucuk["AP50"] - 1.0) < 1e-6, kucuk["AP50"]
    assert abs(buyuk["AP50"] - 1.0) < 1e-6, buyuk["AP50"]
    print("  grup ignore: iki grupta da AP50 = 1.000 (yok sayma calisiyor)")


def _test_uctan_uca():
    import tempfile
    from pathlib import Path

    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "val" / "images").mkdir(parents=True)
        (tmp / "val" / "labels").mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (1280, 720), (40 + 40 * i, 70, 90)).save(
                tmp / "val" / "images" / f"{i}.jpg")
            (tmp / "val" / "labels" / f"{i}.txt").write_text(
                f"0 {0.4 + 0.1*i:.6f} 0.62 0.164 0.062\n")

        net = M.build_model(device="cpu")
        loader = DS.build_dataloaders(tmp, batch_size=2, num_workers=0,
                                      splits=("val",))["val"]
        r = evaluate_split(net, loader, device="cpu", amp=False)
        assert 0.0 <= r["genel"]["AP50"] <= 1.0
        assert len(r["tarama"]) == 10
        assert set(r["gruplar"]) == {"genislik", "kucuk", "yon"}
        topla = sum(v["n_gt"] for v in r["gruplar"]["yon"].values())
        assert topla == 2, topla          # her kutu tam bir yon grubunda
        print(f"  egitilmemis model: AP50 {r['genel']['AP50']:.4f}, "
              f"yon gruplarinda toplam {topla} kutu")


if __name__ == "__main__":
    print("\n[1] AP bilinen deger")
    _test_ap_bilinen()
    print("\n[2] Eslesme")
    _test_eslesme()
    print("\n[3] IoU matrisi")
    _test_iou_matrisi()
    print("\n[4] Bire bir recall")
    _test_bire_bir_recall()
    print("\n[5] Tahmin ignore")
    _test_tahmin_ignore()
    print("\n[6] Ortalama IoU")
    _test_ortalama_iou()
    print("\n[7] Grup ignore")
    _test_grup_ignore()
    print("\n[8] Uctan uca")
    _test_uctan_uca()
    print("\nTUM KONTROLLER GECTI\n")
