"""
ema.py - Plaka Tespit Sistemi V3.3

Agirliklarin ussel hareketli ortalamasi (EMA). Egitim agirliklari her
adimda gurultulu ilerler; EMA kopyasi bu gurultuyu ortalar ve ozellikle
kutu regresyonunu (AP@0.5:0.95) stabilize eder.

    ema = d * ema + (1 - d) * model,     d = decay * (1 - exp(-adim / tau))

Isinma (tau): sifirdan egitimde ilk adimlarda sabit 0.9998 kullanmak
EMA'yi uzun sure rastgele baslangic agirliklarinda tutar. Isinmali d
basta kucuktur (EMA modeli yakindan izler), zamanla decay'e yaklasir.

Otomatik secim (decay=None): ortalama penceresi H = 1/(1-decay) toplam adim
sayisinin %5'i, [100, 5000] araligina kirpilmis; tau = H.
    15 epoch x 313 adim = 4.7k adim -> H 235  (decay 0.99574)
    100 epoch           = 31k adim  -> H 1565 (decay 0.99936)

GroupNorm: modelde BatchNorm yok, yani running_mean/var gibi istatistik
tamponlari yok. Yine de tamponlar (varsa) ortalanmaz, dogrudan kopyalanir.

Kullanim:
    ema = ModelEMA(net, total_steps=N)
    ...optimizer.step()...
    ema.update(net)
    dogrulama / kayit: ema.module
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

__all__ = ["ModelEMA", "auto_decay"]


def auto_decay(total_steps: int, oran: float = 0.05,
               lo: int = 100, hi: int = 5000) -> tuple[float, float]:
    """Toplam adim sayisina gore (decay, tau)."""
    H = float(min(hi, max(lo, oran * max(1, total_steps))))
    return 1.0 - 1.0 / H, H


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float | None = None,
                 tau: float | None = None, total_steps: int | None = None):
        if decay is None:
            if total_steps is None:
                raise ValueError("decay veya total_steps verilmeli")
            decay, tau_oto = auto_decay(total_steps)
            tau = tau if tau is not None else tau_oto
        if not (0.0 < decay < 1.0):
            raise ValueError(f"decay (0,1) araliginda olmali: {decay}")
        self.decay = float(decay)
        self.tau = float(tau if tau is not None else 2000.0)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self._param_adlari = {k for k, _ in self.module.named_parameters()}

    def current_decay(self) -> float:
        return self.decay * (1.0 - math.exp(-self.updates / self.tau))

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.current_decay()
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point and k in self._param_adlari:
                v.mul_(d).add_(src.to(v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src)                 # tampon: ortalanmaz

    def state_dict(self) -> dict:
        return {"model": self.module.state_dict(), "updates": self.updates,
                "decay": self.decay, "tau": self.tau}

    def load_state_dict(self, sd: dict):
        self.module.load_state_dict(sd["model"])
        self.updates = int(sd["updates"])
        self.decay = float(sd["decay"])
        self.tau = float(sd["tau"])


# ------------------------------------------------------------------ testler

def _test_ortalama():
    """Sabit model -> EMA ona yakinsar; isinma basta hizli izler."""
    torch.manual_seed(0)
    m = nn.Linear(3, 2)
    e = ModelEMA(m, decay=0.99, tau=10)
    hedef = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)                       # model ileri gitti
    e.update(m)
    d1 = e.current_decay()
    assert d1 < 0.1, d1                       # ilk adimda neredeyse kopya
    for _ in range(2000):
        e.update(m)
    for k, v in e.module.state_dict().items():
        assert torch.allclose(v, m.state_dict()[k], atol=1e-4), k
    assert not torch.allclose(e.module.weight, hedef["weight"])
    print(f"  ilk adim decay {d1:.4f} (isinma), 2000 adim sonra modele yakinsadi")


def _test_elle():
    """Tek adimin formulu elle hesapla."""
    m = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        m.weight.fill_(0.0)
    e = ModelEMA(m, decay=0.9, tau=1e-9)      # tau ~0 -> d = decay
    with torch.no_grad():
        m.weight.fill_(10.0)
    e.update(m)
    assert abs(e.module.weight.item() - 1.0) < 1e-6   # 0.9*0 + 0.1*10
    e.update(m)
    assert abs(e.module.weight.item() - 1.9) < 1e-6   # 0.9*1 + 0.1*10
    print("  elle: 0 -> 1.0 -> 1.9 (decay 0.9)")


def _test_tampon_ve_kayit():
    """Tamponlar ortalanmaz, kopyalanir; state_dict gidis-donus."""
    m = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    e = ModelEMA(m, decay=0.5, tau=1e-9)
    with torch.no_grad():
        m[1].running_mean.fill_(7.0)
    e.update(m)
    assert torch.allclose(e.module[1].running_mean, torch.full((2,), 7.0))
    sd = e.state_dict()
    e2 = ModelEMA(m, decay=0.1, tau=5)
    e2.load_state_dict(sd)
    assert e2.updates == 1 and e2.decay == 0.5
    for k in sd["model"]:
        assert torch.equal(e2.module.state_dict()[k], sd["model"][k])
    print("  tampon kopyalandi (ortalanmadi); state_dict gidis-donus dogru")


def _test_oto():
    d, t = auto_decay(15 * 313)
    assert abs(t - 234.75) < 1e-6 and abs(d - (1 - 1 / 234.75)) < 1e-12
    d2, t2 = auto_decay(10)
    assert t2 == 100
    d3, t3 = auto_decay(10 ** 7)
    assert t3 == 5000
    print(f"  oto: 4695 adim -> pencere {t:.0f} (decay {d:.5f}); sinirlar 100/5000")


def _test_platenet():
    """Gercek modelle: EMA kopyasi ayri, gradyan almaz, ileri gecis ayni sekil."""
    import model as M
    net = M.build_model(box_param="ltrb")
    e = ModelEMA(net, total_steps=1000)
    assert all(not p.requires_grad for p in e.module.parameters())
    assert e.module.box_param == "ltrb"
    x = torch.randn(1, 3, 960, 960)
    with torch.no_grad():
        assert e.module(x).shape == (1, 5, 120, 120)
    print("  PlateNet: EMA kopyasi gradyansiz, box_param korunuyor")


if __name__ == "__main__":
    print("\n[1] Yakinsama/isinma")
    _test_ortalama()
    print("\n[2] Elle hesap")
    _test_elle()
    print("\n[3] Tampon/kayit")
    _test_tampon_ve_kayit()
    print("\n[4] Otomatik decay")
    _test_oto()
    print("\n[5] PlateNet")
    _test_platenet()
    print("\nTUM KONTROLLER GECTI\n")
