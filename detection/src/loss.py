"""
loss.py - Plaka Tespit Sistemi V3

L = L_Focal + 5 * L_CIoU

V3 bolum 7:
  Ham ciktilar : objectness LOGIT olarak kalir; dx,dy,w,h icin sigmoid.
                 Gercek hedefe sigmoid UYGULANMAZ.
  Merkez       : x_c = (sutun + dx) / G,  y_c = (satir + dy) / G
  Objectness   : Sigmoid Focal Loss, alpha=0.25, gamma=2.
                 Gecerli pozitif VE negatif hucrelerde hesaplanir.
  Focal norm.  : gecerli hucrelerdeki toplam / max(1, batch pozitif sayisi).
                 Pozitif ve negatif katkilar ayrica loglanir.
  Kutu loss    : CIoU, yalniz gercek pozitif hucrelerde.
                 toplam / max(1, pozitif sayisi).
                 Pozitif yoksa gradyan hattiyla uyumlu sifir.
  Guvenlik     : paydalarda epsilon; AMP altinda hassas kisimlar float32;
                 egitimde kutulari erken kirpip gradyanlari bozma.

Normalizasyondaki kritik nokta: gecerli hucre sayisi goruntuden goruntuye
degisir (olculen aralik %46.7 - %100). Sabit 14400 ile bolmek loss olcegini
fotografin en-boy oranina gore kaydirir. Bu yuzden toplam, valid_mask ile
sinirlanir ve payda POZITIF SAYISIDIR.

V3.3 degisiklikleri:
  - HEDEF TENSORU: kanal 1-4 artik pozitif hucrenin ait oldugu GERCEK
    KUTU [xc, yc, w, h] (tuvale gore). V3'te (dx, dy, w, h) idi. Boylece
    cok hucreli atamada her hucre ayni kutuyu hedefler; hedef kodlamasi
    model parametrizasyonundan bagimsiz olur.
  - Tahmin model.decode_boxes ile cozulur (box_param: sigmoid | ltrb).
    Cikarim ve degerlendirme de ayni fonksiyonu kullanir.
  - ignore_mask (istege bagli): True olan NEGATIF hucreler objectness
    loss'undan cikarilir. Cok hucreli atamada kutunun icinde olup pozitif
    secilmeyen hucreler icin kullanilir.
  - npos artik POZITIF HUCRE sayisidir (tek hucrede plaka sayisiyla ayni).
    Focal ve kutu loss'u ayni payda ile bolunur, yani iki terim arasindaki
    denge hucre basina korunur (FCOS/YOLOX sozlesmesi).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import model as M

__all__ = ["DetectionLoss", "sigmoid_focal_loss", "quality_focal_loss",
           "bbox_ciou", "bbox_iou",
           "CH_OBJ", "CH_DX", "CH_DY", "CH_W", "CH_H"]

CH_OBJ, CH_DX, CH_DY, CH_W, CH_H = 0, 1, 2, 3, 4


# --------------------------------------------------------------------- kutu

def _to_corners(boxes: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(N,4) [xc,yc,w,h] -> (x_min, y_min, x_max, y_max)."""
    hw, hh = boxes[:, 2] / 2, boxes[:, 3] / 2
    return (boxes[:, 0] - hw, boxes[:, 1] - hh,
            boxes[:, 0] + hw, boxes[:, 1] + hh)


def bbox_iou(pred: torch.Tensor, target: torch.Tensor,
             eps: float = 1e-7) -> torch.Tensor:
    """Duz IoU. Izleme ve degerlendirme icin; loss CIoU kullanir."""
    px0, py0, px1, py1 = _to_corners(pred)
    tx0, ty0, tx1, ty1 = _to_corners(target)

    iw = (torch.min(px1, tx1) - torch.max(px0, tx0)).clamp(min=0)
    ih = (torch.min(py1, ty1) - torch.max(py0, ty0)).clamp(min=0)
    inter = iw * ih
    union = pred[:, 2] * pred[:, 3] + target[:, 2] * target[:, 3] - inter
    return inter / (union + eps)


def bbox_ciou(pred: torch.Tensor, target: torch.Tensor,
              eps: float = 1e-7) -> torch.Tensor:
    """CIoU (arxiv 1911.08287). (N,4) [xc,yc,w,h], ayni koordinat dunyasinda.

      CIoU = IoU - rho^2 / c^2 - alpha * v

      rho^2 : merkezler arasi uzaklik karesi
      c^2   : iki kutuyu birlikte cevreleyen en kucuk kutunun kosegen karesi
      v     : en-boy orani uyumsuzlugu
      alpha : denge katsayisi; gradyan AKMAZ (makaledeki tanim)

    Kutular kirpilmaz: egitimde erken kirpma gercek bir hatayi maskeler ve
    gradyani bozar (V3 bolum 7).
    """
    px0, py0, px1, py1 = _to_corners(pred)
    tx0, ty0, tx1, ty1 = _to_corners(target)

    iw = (torch.min(px1, tx1) - torch.max(px0, tx0)).clamp(min=0)
    ih = (torch.min(py1, ty1) - torch.max(py0, ty0)).clamp(min=0)
    inter = iw * ih
    union = pred[:, 2] * pred[:, 3] + target[:, 2] * target[:, 3] - inter + eps
    iou = inter / union

    # cevreleyen kutunun kosegeni
    cw = torch.max(px1, tx1) - torch.min(px0, tx0)
    ch = torch.max(py1, ty1) - torch.min(py0, ty0)
    c2 = cw.pow(2) + ch.pow(2) + eps

    # merkez uzakligi
    rho2 = (pred[:, 0] - target[:, 0]).pow(2) + (pred[:, 1] - target[:, 1]).pow(2)

    # en-boy orani terimi
    v = (4 / math.pi ** 2) * (
        torch.atan(target[:, 2] / (target[:, 3] + eps))
        - torch.atan(pred[:, 2] / (pred[:, 3] + eps))
    ).pow(2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)

    return iou - rho2 / c2 - alpha * v


# -------------------------------------------------------------------- focal

def sigmoid_focal_loss(logits: torch.Tensor,
                       targets: torch.Tensor,
                       alpha: float = 0.25,
                       gamma: float = 2.0) -> torch.Tensor:
    """Elemanbazli focal loss; indirgeme YOK (maskeleme cagirana ait).

        p_t     = p*t + (1-p)*(1-t)
        alpha_t = alpha*t + (1-alpha)*(1-t)
        loss    = alpha_t * (1-p_t)^gamma * BCE

    BCE icin binary_cross_entropy_with_logits kullanilir: logsumexp ile
    sayisal olarak kararlidir, sigmoid+log ikilisinden guvenlidir.
    """
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * (1 - p_t).pow(gamma) * ce


def quality_focal_loss(logits: torch.Tensor,
                       targets: torch.Tensor,
                       beta: float = 2.0) -> torch.Tensor:
    """Quality Focal Loss (Li et al. 2020). Indirgeme YOK.

        loss = |y - sigma(x)|^beta * BCE(x, y)

    Focal'dan tek farki hedefin IKILI OLMAMASI: y artik [0,1] araliginda
    surekli bir "kalite" degeri, pozitif hucrelerde tahmin edilen kutunun
    GT ile IoU'su.

    Neden gerekti (V3.1'de olculen):
      - Tesla fotografi: kutu IoU 0.608, skor 0.0294
      - 07LBT31: plaka tam cepheden ve net, skor 0.02; ayni karede
        otoyol portal kafesi 0.25, bariyer 0.04
      - Skor ile kutu kalitesi arasinda r2 = %0.5

    Ikili hedefle ("atanmis hucre -> 1.0") skorun kutu kalitesiyle hicbir
    bagi kurulmuyor. Model mukemmel bir kutu uretip ona 0.02 verebiliyor
    ve loss bunu cezalandirmiyor. IoU'yu hedef yapinca iki bas birbirine
    baglaniyor: iyi konumlandiran hucre yuksek hedef aliyor.

    Negatiflerde y=0 oldugu icin loss sigma^beta * (-log(1-sigma))'ya
    indirgeniyor; bu, alpha=0 ve gamma=beta ile focal'in ta kendisi
    (focal'da negatifin agirligi alpha_t = 1-alpha). Yani tek formul hem
    pozitifi hem negatifi kapsiyor, ayri bir negatif terimi gerekmiyor.

    Hedef GRADYAN TASIMAZ: IoU detach edilmis gelmeli, yoksa objectness
    gradyani kutu basina sizar ve model loss'u kutuyu bozarak dusurmeyi
    ogrenir.
    """
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    return (targets - p).abs().pow(beta) * ce


# --------------------------------------------------------------------- loss

class DetectionLoss(nn.Module):
    """V3 loss'u. forward(raw, target, valid_mask) -> dict.

    raw        : (B,5,G,G) modelin HAM ciktisi
    target     : (B,5,G,G) Dataset'in urettigi hedef
    valid_mask : (B,G,G) bool; dolgu hucreleri False

    Donen dict:
      loss        : geri yayilim icin skaler
      focal, ciou : normalize edilmis bilesenler (loglama)
      focal_pos / focal_neg : katkilarin ayrismasi (V3 bolum 7)
      focal_sum, ciou_sum, npos : gradient accumulation icin ham toplamlar
      mean_iou, npos_f : izleme (gradyansiz)

    Gradient accumulation: mikrobatch ortalamalarini korlemesine ortalamak
    yerine focal_sum ve ciou_sum biriktirilip pencerenin TOPLAM pozitif
    sayisina bolunur (V3 bolum 9).
    """

    def __init__(self,
                 alpha: float = 0.25,
                 gamma: float = 2.0,
                 box_weight: float = 5.0,
                 eps: float = 1e-7,
                 objectness: str = "focal",
                 qfl_beta: float = 2.0,
                 qfl_alpha: float | None = None,
                 box_param: str = "sigmoid"):
        """objectness: "focal" (V3, ikili hedef) | "qfl" (V3.2, IoU hedefi).

        qfl_alpha None ise saf QFL - makaledeki tanim. Sayi verilirse
        focal'daki gibi alpha_t carpani eklenir; pozitif/negatif dengesini
        focal ile ayni tutmak istersen 0.25 ver, ama o zaman iki degisken
        birden oynamis olursun.
        """
        super().__init__()
        if objectness not in {"focal", "qfl"}:
            raise ValueError(f"objectness: beklenmeyen deger {objectness!r}")
        self.alpha = alpha
        self.gamma = gamma
        self.box_weight = box_weight
        self.eps = eps
        self.objectness = objectness
        self.qfl_beta = qfl_beta
        self.qfl_alpha = qfl_alpha
        if box_param not in ("sigmoid", "ltrb"):
            raise ValueError(f"box_param: {box_param!r}")
        self.box_param = box_param

    def forward(self, raw: torch.Tensor, target: torch.Tensor,
                valid_mask: torch.Tensor,
                ignore_mask: torch.Tensor | None = None) -> dict:
        if raw.shape != target.shape:
            raise ValueError(f"sekil uyusmuyor: {tuple(raw.shape)} vs "
                             f"{tuple(target.shape)}")
        if raw.shape[1] != 5:
            raise ValueError(f"(B,5,G,G) bekleniyordu: {tuple(raw.shape)}")

        # AMP altinda hassas kisimlar float32 (V3 bolum 7)
        raw = raw.float()
        target = target.float()
        B, _, G, _ = raw.shape

        valid = valid_mask.to(raw.device, torch.bool)
        obj_t = target[:, CH_OBJ]
        pos = obj_t > 0.5
        npos = int(pos.sum())
        norm = max(1, npos)                      # V3: max(1, batch pozitif)

        # ------------------------------------------------------------ kutu
        # SIRA DEGISTI (V3.2): kutu once hesaplaniyor, cunku QFL'in
        # objectness hedefi buradan cikan IoU.
        iou_d = None
        if npos == 0:
            # gradyan hattiyla uyumlu sifir: graf kopmasin diye raw'a bagli
            ciou_sum = raw.sum() * 0.0
            ciou = ciou_sum
            mean_iou = torch.zeros((), device=raw.device)
            b = r = c = None
        else:
            b, r, c = torch.where(pos)

            # ortak cozumleme: model, eval ve cikarim ile AYNI formul
            hamm = raw[:, CH_DX:CH_H + 1].permute(0, 2, 3, 1)[b, r, c]   # (N,4)
            pred = M.decode_boxes(hamm, r, c, G, self.box_param)

            # hedef: pozitif hucrenin ait oldugu gercek kutu, son haliyle
            gt = target[:, CH_DX:CH_H + 1].permute(0, 2, 3, 1)[b, r, c]

            ciou_sum = (1.0 - bbox_ciou(pred, gt, self.eps)).sum()
            ciou = ciou_sum / norm
            with torch.no_grad():
                iou_d = bbox_iou(pred, gt, self.eps).clamp_(0.0, 1.0)
                mean_iou = iou_d.mean()

        # ---------------------------------------------------- objectness
        if self.objectness == "qfl":
            # Hedef: pozitif hucrelerde IoU, digerlerinde 0.
            # no_grad altinda uretildi -> objectness gradyani kutu basina
            # SIZMAZ. Sizsaydi model loss'u kutuyu bozarak dusururdu.
            obj_hedef = torch.zeros_like(obj_t)
            if npos:
                obj_hedef[b, r, c] = iou_d.to(obj_hedef.dtype)
            fl = quality_focal_loss(raw[:, CH_OBJ], obj_hedef, self.qfl_beta)
            if self.qfl_alpha is not None:
                at = (self.qfl_alpha * obj_hedef
                      + (1 - self.qfl_alpha) * (1 - obj_hedef))
                fl = fl * at
        else:
            obj_hedef = obj_t
            fl = sigmoid_focal_loss(raw[:, CH_OBJ], obj_t,
                                    self.alpha, self.gamma)

        sayilan = valid                           # dolgu hucreleri dusurulur
        if ignore_mask is not None:
            # yok sayilan NEGATIFLER dusurulur; pozitifler her zaman sayilir
            ign = ignore_mask.to(raw.device, torch.bool) & ~pos
            sayilan = sayilan & ~ign
        fl = fl * sayilan

        focal_sum = fl.sum()
        with torch.no_grad():
            focal_pos = fl[pos & sayilan].sum()
            focal_neg = fl[(~pos) & sayilan].sum()
            mean_hedef = (obj_hedef[pos].mean() if npos
                          else torch.zeros((), device=raw.device))
        focal = focal_sum / norm

        loss = focal + self.box_weight * ciou

        return {
            "loss": loss,
            "focal": focal.detach(),
            "ciou": ciou.detach(),
            "focal_pos": focal_pos / norm,
            "focal_neg": focal_neg / norm,
            "focal_sum": focal_sum.detach(),
            "ciou_sum": ciou_sum.detach(),
            "npos": npos,
            "nvalid": int(valid.sum()),
            "mean_iou": mean_iou,
            "mean_hedef": mean_hedef,     # QFL'de pozitiflerin ortalama hedefi
        }


# ------------------------------------------------------------------ testler

def _logit(p):
    return math.log(p / (1 - p))


def _yapay(B=2, G=120, npos_per=1, seed=0):
    """Hedef ve ona TAM uyan ham cikti uretir."""
    torch.manual_seed(seed)
    target = torch.zeros(B, 5, G, G)
    valid = torch.zeros(B, G, G, dtype=torch.bool)
    valid[:, 15:105, :] = True                    # 16:9 benzeri

    yerler = []
    for b in range(B):
        for k in range(npos_per):
            r, c = 40 + 7 * k + 3 * b, 50 + 11 * k + 5 * b
            # V3.3: hedef kanallari gercek kutu [xc, yc, w, h]
            target[b, CH_OBJ, r, c] = 1.0
            target[b, CH_DX, r, c] = (c + 0.16) / G
            target[b, CH_DY, r, c] = (r + 0.61) / G
            target[b, CH_W, r, c] = 0.164
            target[b, CH_H, r, c] = 0.0349
            yerler.append((b, r, c))

    raw = torch.full((B, 5, G, G), -10.0)         # objectness: kesin negatif
    raw[:, CH_DX:] = 0.0
    for b, r, c in yerler:
        raw[b, CH_OBJ, r, c] = 10.0               # kesin pozitif
        raw[b, CH_DX, r, c] = _logit(0.16)
        raw[b, CH_DY, r, c] = _logit(0.61)
        raw[b, CH_W, r, c] = _logit(0.164)
        raw[b, CH_H, r, c] = _logit(0.0349)
    return raw, target, valid


def _test_ciou_degerleri():
    a = torch.tensor([[0.5, 0.5, 0.2, 0.1]])
    assert abs(bbox_ciou(a, a).item() - 1.0) < 1e-5

    p = torch.tensor([[0.5, 0.5, 0.2, 0.1]])
    t = torch.tensor([[0.6, 0.5, 0.2, 0.1]])
    # elle: IoU=1/3, rho2=0.01, c2=0.1, v=0 -> CIoU = 1/3 - 0.1
    beklenen = 1 / 3 - 0.1
    got = bbox_ciou(p, t).item()
    assert abs(got - beklenen) < 1e-4, (got, beklenen)

    # kesismeyen kutular: CIoU negatif olmali, IoU=0
    f = torch.tensor([[0.9, 0.9, 0.05, 0.02]])
    assert bbox_iou(p, f).item() == 0.0
    assert bbox_ciou(p, f).item() < 0
    print(f"  ayni kutu CIoU=1.0  kaydirilmis {got:.5f} (beklenen {beklenen:.5f})  "
          f"kesismeyen {bbox_ciou(p, f).item():.3f}")


def _test_mukemmel_tahmin():
    raw, target, valid = _yapay()
    out = DetectionLoss()(raw, target, valid)
    print(f"  loss {out['loss']:.3e}  focal {out['focal']:.3e}  "
          f"ciou {out['ciou']:.3e}  IoU {out['mean_iou']:.4f}")
    assert out["loss"] < 1e-3
    assert out["mean_iou"] > 0.999
    assert out["npos"] == 2


def _test_baslangic_degerleri():
    """Egitilmemis modelin basladigi yer: p=0.01, kutu medyanda."""
    raw, target, valid = _yapay()
    raw = torch.full_like(raw, 0.0)
    raw[:, CH_OBJ] = _logit(0.01)
    raw[:, CH_W] = _logit(0.179914)
    raw[:, CH_H] = _logit(0.037832)
    out = DetectionLoss()(raw, target, valid)
    print(f"  focal {out['focal']:.4f} (poz {out['focal_pos']:.4f} / "
          f"neg {out['focal_neg']:.6f})   ciou {out['ciou']:.4f}   "
          f"IoU {out['mean_iou']:.3f}   loss {out['loss']:.4f}")
    assert 0.5 < out["focal"] < 2.0            # pozitif katki baskin
    assert out["focal_neg"] < 0.05             # bias sayesinde negatifler sessiz


def _test_bias_sifir_olsaydi():
    """Objectness bias=0 ile karsilastirma: negatif katki patlamali."""
    raw, target, valid = _yapay()
    raw = torch.zeros_like(raw)
    out = DetectionLoss()(raw, target, valid)
    print(f"  bias=0 : focal {out['focal']:.1f} (neg {out['focal_neg']:.1f})"
          f"  -> dogru bias ile ~0.00 idi")
    assert out["focal_neg"] > 100


def _test_maske_etkisi():
    raw, target, valid = _yapay()
    L = DetectionLoss()
    a = L(raw, target, valid)["loss"].item()
    bozuk = raw.clone()
    bozuk[:, CH_OBJ, :15, :] = 10.0            # dolgu bolgesine sahte tespit
    bozuk[:, CH_OBJ, 105:, :] = 10.0
    b = L(bozuk, target, valid)["loss"].item()
    assert abs(a - b) < 1e-6, (a, b)

    # maskesiz olsaydi ceza alacakti
    hepsi = torch.ones_like(valid)
    c = L(bozuk, target, hepsi)["loss"].item()
    print(f"  dolguda sahte tespit: maskeli {b:.3e}  maskesiz {c:.1f}")
    assert c > 100


def _test_pozitif_yok():
    raw, target, valid = _yapay()
    target = torch.zeros_like(target)          # hic plaka yok
    raw = raw.clone().requires_grad_(True)
    out = DetectionLoss()(raw, target, valid)
    assert out["npos"] == 0
    assert out["ciou"].item() == 0.0
    assert torch.isfinite(out["loss"])
    out["loss"].backward()                     # graf kopmamali
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    print(f"  pozitif yok: loss {out['loss']:.4f}, ciou 0, backward calisti")


def _test_normalizasyon():
    """Ayni icerigi iki katina cikarmak normalize loss'u degistirmemeli."""
    raw, target, valid = _yapay(B=2)
    L = DetectionLoss()
    raw2 = torch.cat([raw, raw])
    t2 = torch.cat([target, target])
    v2 = torch.cat([valid, valid])
    a = L(raw, target, valid)
    b = L(raw2, t2, v2)
    assert b["npos"] == 2 * a["npos"]
    assert abs(a["loss"].item() - b["loss"].item()) < 1e-6
    print(f"  B=2 loss {a['loss']:.3e} == B=4 loss {b['loss']:.3e}  "
          f"(npos {a['npos']} -> {b['npos']})")


def _test_gradyan():
    raw, target, valid = _yapay()
    raw = raw.clone()
    raw[:, CH_W] += 0.4                        # kutu dalini hatali yap
    raw.requires_grad_(True)
    out = DetectionLoss()(raw, target, valid)
    out["loss"].backward()
    g = raw.grad
    assert torch.isfinite(g).all()
    g_obj = g[:, CH_OBJ].abs().sum().item()
    g_box = g[:, CH_DX:].abs().sum().item()
    print(f"  gradyan: objectness {g_obj:.3e}   kutu {g_box:.3e}")
    assert g_obj > 0 and g_box > 0
    # kutu gradyani yalniz pozitif hucrelerde olmali
    pos = target[:, CH_OBJ] > 0.5
    assert g[:, CH_DX:][~pos.unsqueeze(1).expand(-1, 4, -1, -1)].abs().sum() == 0


def _test_amp():
    raw, target, valid = _yapay()
    out = DetectionLoss()(raw.half(), target, valid)
    assert torch.isfinite(out["loss"]), out["loss"]
    print(f"  float16 girdi: loss {out['loss']:.3e} sonlu")


def _test_model_ile():
    import model as M
    torch.manual_seed(0)
    net = M.build_model()
    x = torch.randn(2, 3, 960, 960)
    _, target, valid = _yapay(B=2)
    out = DetectionLoss()(net(x), target, valid)
    out["loss"].backward()
    opt = torch.optim.SGD(net.parameters(), lr=1e-3)
    opt.step()
    opt.zero_grad(set_to_none=True)

    out2 = DetectionLoss()(net(x), target, valid)
    out2["loss"].backward()
    olu = [n for n, p in net.named_parameters()
           if p.grad is None or p.grad.abs().sum() == 0]
    print(f"  model+loss: loss {out['loss']:.4f}  focal {out['focal']:.4f}  "
          f"ciou {out['ciou']:.4f}  IoU {out['mean_iou']:.3f}")
    print(f"  adim 1 sonrasi gradyan ulasmayan parametre: {len(olu)}")
    assert not olu


def _test_qfl_hedef_iou():
    """QFL hedefi IoU olmali: mukemmel kutu -> hedef 1.0, bozuk kutu -> IoU."""
    raw, target, valid = _yapay()
    L = DetectionLoss(objectness="qfl")

    out = L(raw, target, valid)
    print(f"  mukemmel kutu: IoU {out['mean_iou']:.4f}  hedef {out['mean_hedef']:.4f}")
    assert abs(out["mean_hedef"].item() - out["mean_iou"].item()) < 1e-6

    # kutuyu boz: genislik yarisina insin
    bozuk = raw.clone()
    b, r, c = torch.where(target[:, CH_OBJ] > 0.5)
    bozuk[b, CH_W, r, c] = _logit(0.164 / 2)
    out2 = L(bozuk, target, valid)
    print(f"  bozuk kutu   : IoU {out2['mean_iou']:.4f}  hedef {out2['mean_hedef']:.4f}")
    assert abs(out2["mean_hedef"].item() - out2["mean_iou"].item()) < 1e-6
    assert out2["mean_iou"] < out["mean_iou"] - 0.3


def _test_qfl_hedef_gradyan_tasimaz():
    """EN KRITIK: IoU hedefi detach olmali.

    Sizarsa model objectness loss'unu KUTUYU BOZARAK dusurmeyi ogrenir -
    hedefi kendi tahminine yaklastirmak loss'u azaltir. Sessiz bir
    cokustur: loss duser, kutular bozulur.

    Test: box_weight=0 ile yalniz objectness aktif. Kutu kanallari
    gradyan ALMAMALI.
    """
    raw, target, valid = _yapay()
    raw = raw.clone().requires_grad_(True)
    DetectionLoss(objectness="qfl", box_weight=0.0)(raw, target, valid)["loss"].backward()

    g = raw.grad
    g_obj = g[:, CH_OBJ].abs().sum().item()
    g_box = g[:, CH_DX:].abs().sum().item()
    print(f"  box_weight=0:  objectness gradyani {g_obj:.3e}   kutu gradyani {g_box:.3e}")
    assert g_obj > 0, "objectness gradyan almali"
    assert g_box == 0.0, f"kutuya gradyan SIZDI: {g_box}"


def _test_qfl_optimum_skor():
    """QFL'in pozitif hucredeki minimumu sigma = IoU noktasinda.

    Ikili hedefte optimum hep 1.0 idi ve skorun kutu kalitesiyle bagi
    yoktu. Simdi model 'ne kadar iyi tespit' sorusunu cevapliyor.
    """
    y = torch.tensor([0.60])                       # kutunun IoU'su
    sig = torch.linspace(0.02, 0.98, 97)
    kayip = quality_focal_loss(torch.logit(sig), y.expand_as(sig))
    en = float(sig[kayip.argmin()])
    print(f"  hedef IoU 0.60  ->  loss minimumu sigma = {en:.2f}")
    assert abs(en - 0.60) < 0.03

    for hedef in (0.30, 0.75, 0.90):
        k = quality_focal_loss(torch.logit(sig), torch.full_like(sig, hedef))
        e = float(sig[k.argmin()])
        print(f"  hedef {hedef:.2f}      ->  minimum sigma = {e:.2f}")
        assert abs(e - hedef) < 0.03


def _test_qfl_negatif_focal_ile_ayni():
    """Negatiflerde (y=0) QFL, alpha=0 gamma=beta focal'a indirgenmeli.

    Focal'da negatifin agirligi alpha_t = 1-alpha, yani esitlik alpha=0'da
    kuruluyor. V3'teki alpha=0.25 ile negatifler 0.75 agirlik aliyordu;
    saf QFL'de 1.0 aliyor, yani negatif baski %33 artiyor. Bu, QFL'e
    gecerken degisen ikinci sey - bilerek.
    """
    x = torch.linspace(-8, 4, 200)
    sifir = torch.zeros_like(x)
    a = quality_focal_loss(x, sifir, beta=2.0)
    b = sigmoid_focal_loss(x, sifir, alpha=0.0, gamma=2.0)
    fark = (a - b).abs().max().item()
    print(f"  y=0 icin QFL vs focal(alpha=0,gamma=2): en buyuk fark {fark:.3e}")
    v3 = sigmoid_focal_loss(x, sifir, alpha=0.25, gamma=2.0)
    print(f"  V3 (alpha=0.25) negatif agirligi QFL'in {(v3/a.clamp_min(1e-30)).median():.2f} kati")
    assert fark < 1e-6


def _test_qfl_olculen_senaryo():
    """07LBT31 senaryosu: iyi kutu, dusuk skor. Iki loss ne diyor?"""
    raw, target, valid = _yapay(B=1)
    b, r, c = torch.where(target[:, CH_OBJ] > 0.5)
    raw = raw.clone()
    raw[b, CH_OBJ, r, c] = _logit(0.02)            # olculen skor: 0.02

    f = DetectionLoss(objectness="focal")(raw, target, valid)
    q = DetectionLoss(objectness="qfl")(raw, target, valid)
    print(f"  kutu IoU {f['mean_iou']:.3f}, skor 0.02")
    print(f"    focal: pozitif katki {f['focal_pos']:.4f}")
    print(f"    qfl  : pozitif katki {q['focal_pos']:.4f}  "
          f"(hedef {q['mean_hedef']:.3f})")
    assert q["focal_pos"] > f["focal_pos"], "QFL bu hatayi daha agir cezalandirmali"
    print(f"    -> QFL cezasi {q['focal_pos']/f['focal_pos']:.1f} kat buyuk")


def _ltrb_ham(kutu, r, c, G=120):
    """Bilinen kutuyu (r,c) hucresinden ifade eden ham ltrb degerleri."""
    xc, yc, w, h = kutu
    ax, ay = (c + 0.5) / G, (r + 0.5) / G
    d = [(ax - (xc - w / 2)) * G, (ay - (yc - h / 2)) * G,
         ((xc + w / 2) - ax) * G, ((yc + h / 2) - ay) * G]
    return [M._softplus_inv(v) for v in d]


def _test_ltrb_cok_hucre():
    """Cok hucreli hedef + ltrb: her hucre kutuyu kusursuz ifade ederse loss ~0.

    Ayni plakaya ait 5 yatay hucre; hepsinin hedefi AYNI gercek kutu.
    """
    G = 120
    kutu = (0.5, 0.5, 0.16, 0.035)
    hucreler = [(60, cc) for cc in (57, 58, 59, 60, 61)]
    target = torch.zeros(1, 5, G, G)
    raw = torch.full((1, 5, G, G), -10.0)
    raw[:, 1:] = 0.0
    valid = torch.ones(1, G, G, dtype=torch.bool)
    for r, c in hucreler:
        target[0, CH_OBJ, r, c] = 1.0
        target[0, 1:, r, c] = torch.tensor(kutu)
        raw[0, CH_OBJ, r, c] = 10.0
        raw[0, 1:, r, c] = torch.tensor(_ltrb_ham(kutu, r, c))
    for obj in ("focal", "qfl"):
        out = DetectionLoss(box_param="ltrb", objectness=obj)(raw, target, valid)
        assert out["npos"] == 5
        assert out["mean_iou"] > 0.9999, out["mean_iou"]
        assert out["ciou"] < 1e-4, out["ciou"]
    # sigmoid parametrizasyonu merkez disi hucreyi ifade EDEMEZ -> IoU duser
    raw_s = raw.clone()
    raw_s[0, 1:] = 0.0
    out_s = DetectionLoss(box_param="sigmoid")(raw_s, target, valid)
    print(f"  ltrb 5 hucre: IoU {out['mean_iou']:.5f}, ciou {out['ciou']:.2e}  "
          f"| ayni hedef sigmoid ile (kotu tahmin) IoU {out_s['mean_iou']:.3f}")


def _test_ignore_mask():
    """ignore_mask: yok sayilan negatifler loss'a girmez, pozitifler girer."""
    raw, target, valid = _yapay()
    L = DetectionLoss()
    bozuk = raw.clone()
    bozuk[:, CH_OBJ, 0:20, 0:30] = 5.0              # negatif bolgede yanlis skor
    a = L(bozuk, target, valid)["loss"].item()
    ign = torch.zeros_like(valid)
    ign[:, 0:20, 0:30] = True
    b = L(bozuk, target, valid, ign)["loss"].item()
    c = L(raw, target, valid)["loss"].item()
    assert b < a and abs(b - c) < 1e-6, (a, b, c)
    # pozitif hucreyi ignore etmek onu loss'tan CIKARMAMALI
    pos = target[:, CH_OBJ] > 0.5
    zayif = raw.clone()
    zayif[:, CH_OBJ][pos] = -5.0
    d1 = L(zayif, target, valid)["focal_pos"].item()
    d2 = L(zayif, target, valid, pos.clone())["focal_pos"].item()
    assert abs(d1 - d2) < 1e-9 and d1 > 0
    print(f"  ignore: yanlis skorlu bolge loss {a:.2f} -> {b:.2e}; "
          f"pozitifler ignore ile dusmuyor ({d1:.3f})")


if __name__ == "__main__":
    print("\n[0a] ltrb + cok hucre")
    _test_ltrb_cok_hucre()
    print("\n[0b] ignore_mask")
    _test_ignore_mask()
    print("\n[1] CIoU degerleri")
    _test_ciou_degerleri()
    print("\n[2] Mukemmel tahmin")
    _test_mukemmel_tahmin()
    print("\n[3] Baslangic degerleri")
    _test_baslangic_degerleri()
    print("\n[4] Bias=0 karsilastirmasi")
    _test_bias_sifir_olsaydi()
    print("\n[5] valid_mask etkisi")
    _test_maske_etkisi()
    print("\n[6] Pozitif yok")
    _test_pozitif_yok()
    print("\n[7] Normalizasyon")
    _test_normalizasyon()
    print("\n[8] Gradyan")
    _test_gradyan()
    print("\n[9] AMP")
    _test_amp()
    print("\n[10] Model ile uctan uca")
    _test_model_ile()
    print("\n[11] QFL hedefi IoU")
    _test_qfl_hedef_iou()
    print("\n[12] QFL hedefi detach")
    _test_qfl_hedef_gradyan_tasimaz()
    print("\n[13] QFL optimum skor")
    _test_qfl_optimum_skor()
    print("\n[14] QFL negatif = focal")
    _test_qfl_negatif_focal_ile_ayni()
    print("\n[15] Olculen senaryo")
    _test_qfl_olculen_senaryo()
    print("\nTUM KONTROLLER GECTI\n")
