"""
model.py - Plaka Tespit Sistemi V3

Sifirdan residual CNN. Hazir ResNet veya onceden egitilmis agirlik yok.

  girdi   (B, 3, 960, 960)
  cikti   (B, 5, 120, 120)   -> objectness(logit), dx, dy, w, h  (ham)

Yapi (V3 bolum 4 ve 5):
  Ilk alti conv : her satir Conv -> GroupNorm -> ReLU, dilation=1, pooling yok
                  3->16 s1 | 16->32 s2 | 32->32 s1 | 32->64 s2 | 64->64 s1 | 64->128 s2
                  cikti (B,128,120,120), yerel teorik RF 29, atlama 8
  Uc residual blok : 128->128, 3x3, stride 1, padding=dilation, projection yok
                  Conv -> GN -> ReLU -> Conv -> GN -> girdiyle toplama -> ReLU
                  dilation 1,2 | 3,5 | 7,1
  Iki ayri dal  : 3x3 Conv(128->128) -> GN -> ReLU -> 1x1 Conv
                  objectness 1 kanal, kutu 4 kanal. Son katmanlarda GN/ReLU yok.

Receptive field: atlama Conv 6'dan sonra 8'de sabit, her 3x3 dilated conv
2d*8 = 16d piksel ekler, yani RF = 29 + 16 * toplam(dilation) = 349.

Baslatma (V3 bolum 6):
  gizli conv   : Kaiming normal, fan_out, ReLU kazanci; GN oncesinde bias=False
  GN           : gamma=1, beta=0; her residual blogun IKINCI GN'inde gamma=0
  son 1x1      : normal(0, 0.01), bias acik
  objectness bias : log(0.01/0.99) = -4.5951
  kutu bias       : [0, 0, logit(m_w), logit(m_h)] = [0, 0, -1.5169, -3.2360]

Cikti kanal sirasi dataset.py'deki CH_OBJ..CH_H ile AYNI olmak zorundadir.

V3.3 - kutu parametrizasyonu (box_param):
  "sigmoid" (V3) : kanal 1-4 = dx, dy, w, h; hepsi sigmoid.
                   xc = (sutun + dx)/G. dx [0,1) oldugu icin bir hucre
                   YALNIZ kendi icindeki merkezi ifade edebilir -> tek hucre
                   atamasiyla zorunlu.
  "ltrb"   (V3.3): kanal 1-4 = l, t, r, b; softplus, GRID HUCRESI biriminde,
                   hucre merkezinden kutu kenarlarina uzaklik.
                   x0 = (sutun+0.5)/G - l/G,  x1 = (sutun+0.5)/G + r/G
                   Merkezden uzak bir hucre de kutunun tamamini ifade
                   edebilir -> cok hucreli atama icin gerekli.
                   Baslangic bias'i: l=r=m_w*G/2, t=b=m_h*G/2, yani her
                   hucre basta kendi merkezinde medyan boyutlu kutu ongorur.
  Hangi parametrizasyonun kullanildigi checkpoint'te "model_cfg" olarak
  saklanir; build_from_checkpoint onu okur. Eski (model_cfg'siz)
  checkpoint'ler "sigmoid" kabul edilir.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PlateNet", "build_model", "build_from_checkpoint",
           "decode_predictions", "decode_boxes", "BOX_PARAMS",
           "DEFAULT_M_W", "DEFAULT_M_H", "GN_GROUPS"]

BOX_PARAMS = ("sigmoid", "ltrb")

DEFAULT_M_W = 0.179914
DEFAULT_M_H = 0.037832
DEFAULT_PRIOR = 0.01

GN_GROUPS = {16: 2, 32: 4, 64: 8, 128: 8}

CH_OBJ, CH_DX, CH_DY, CH_W, CH_H = 0, 1, 2, 3, 4


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _softplus_inv(y: float) -> float:
    """softplus(x) = y  ->  x = log(exp(y) - 1). Buyuk y'de tasmaz."""
    return y + math.log(-math.expm1(-y))


def decode_boxes(box_raw: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor,
                 grid: int, box_param: str = "sigmoid") -> torch.Tensor:
    """Ham kutu kanallari -> (N,4) [xc,yc,w,h], tuvale gore normalize.

    box_raw : (N,4) secilmis hucrelerin HAM ciktisi (sigmoid/softplus oncesi)
    rows, cols : (N,) o hucrelerin indeksleri
    Egitim (loss), degerlendirme ve cikarim AYNI fonksiyonu kullanir;
    iki yerde farkli formul olmasi sessiz bir hatadir.
    """
    rows = rows.to(box_raw.dtype)
    cols = cols.to(box_raw.dtype)
    if box_param == "sigmoid":
        s = torch.sigmoid(box_raw)
        return torch.stack([(cols + s[:, 0]) / grid, (rows + s[:, 1]) / grid,
                            s[:, 2], s[:, 3]], dim=1)
    if box_param == "ltrb":
        d = F.softplus(box_raw)
        ax, ay = (cols + 0.5) / grid, (rows + 0.5) / grid
        x0, x1 = ax - d[:, 0] / grid, ax + d[:, 2] / grid
        y0, y1 = ay - d[:, 1] / grid, ay + d[:, 3] / grid
        return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], dim=1)
    raise ValueError(f"box_param: {box_param!r}")


def _norm(ch: int, kind: str) -> nn.Module:
    if kind == "none":
        return nn.Identity()
    g = GN_GROUPS.get(ch)
    if g is None:
        raise ValueError(f"GN grup sayisi tanimsiz: {ch} kanal")
    return nn.GroupNorm(g, ch)


def _cbr(cin: int, cout: int, stride: int, kind: str) -> nn.Sequential:
    """Conv -> GroupNorm -> ReLU. GN oncesi bias gereksiz: GN onu goturur."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        _norm(cout, kind),
        nn.ReLU(inplace=True),
    )


class ResidualBlock(nn.Module):
    """Conv -> GN -> ReLU -> Conv -> GN -> (+girdi) -> ReLU. Projection yok."""

    def __init__(self, ch: int, d1: int, d2: int, kind: str = "gn"):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=d1, dilation=d1, bias=False)
        self.norm1 = _norm(ch, kind)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=d2, dilation=d2, bias=False)
        self.norm2 = _norm(ch, kind)
        self.relu = nn.ReLU(inplace=True)
        self.dilations = (d1, d2)

    def forward(self, x):
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.relu(y + x)


class Head(nn.Module):
    """3x3 Conv(128->128) -> GN -> ReLU -> 1x1 Conv(128->out). Sonda GN/ReLU yok."""

    def __init__(self, ch: int, out_ch: int, kind: str = "gn"):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(ch, ch, 3, stride=1, padding=1, bias=False),
            _norm(ch, kind),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(ch, out_ch, 1, bias=True)

    def forward(self, x):
        return self.out(self.stem(x))


class PlateNet(nn.Module):
    """V3 mimarisi. Ham cikti (B,5,120,120): objectness logit + dx,dy,w,h."""

    DILATIONS = ((1, 2), (3, 5), (7, 1))

    def __init__(self,
                 m_w: float = DEFAULT_M_W,
                 m_h: float = DEFAULT_M_H,
                 prior: float = DEFAULT_PRIOR,
                 norm: str = "gn",
                 eps: float = 1e-6,
                 box_param: str = "sigmoid",
                 grid: int = 120):
        super().__init__()
        if norm not in {"gn", "none"}:
            raise ValueError(f"norm: {norm!r}")
        if box_param not in BOX_PARAMS:
            raise ValueError(f"box_param: {box_param!r}, beklenen {BOX_PARAMS}")
        self.norm_kind = norm
        self.box_param = box_param
        self.grid = grid

        self.stem = nn.Sequential(
            _cbr(3,   16, 1, norm),     # 960
            _cbr(16,  32, 2, norm),     # 480
            _cbr(32,  32, 1, norm),     # 480
            _cbr(32,  64, 2, norm),     # 240
            _cbr(64,  64, 1, norm),     # 240
            _cbr(64, 128, 2, norm),     # 120
        )

        self.blocks = nn.Sequential(*[
            ResidualBlock(128, d1, d2, norm) for d1, d2 in self.DILATIONS
        ])

        self.obj_head = Head(128, 1, norm)
        self.box_head = Head(128, 4, norm)

        self._init_weights(m_w, m_h, prior, eps)

    def _init_weights(self, m_w, m_h, prior, eps):
        # 1) genel baslatma
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out",
                                        nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.GroupNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

        # 2) her residual blogun ikinci GN'i gamma=0 -> blok basta kimlik
        for blk in self.blocks:
            if isinstance(blk.norm2, nn.GroupNorm):
                nn.init.zeros_(blk.norm2.weight)

        # 3) son 1x1: kucuk agirlik, bias ciktiyi belirlesin diye
        #    SIRA onemli: genel baslatma bias'lari sifirladi, bu adim sonra gelir
        for head in (self.obj_head, self.box_head):
            nn.init.normal_(head.out.weight, mean=0.0, std=0.01)
            nn.init.zeros_(head.out.bias)

        # 4) ilk tahmini belirleyen bias'lar
        mw = min(max(m_w, eps), 1 - eps)
        mh = min(max(m_h, eps), 1 - eps)
        with torch.no_grad():
            self.obj_head.out.bias.fill_(_logit(prior))
            if self.box_param == "sigmoid":
                kb = [0.0, 0.0, _logit(mw), _logit(mh)]
            else:   # ltrb: hucre merkezinden kenarlara, hucre biriminde
                yw = _softplus_inv(mw * self.grid / 2)
                yh = _softplus_inv(mh * self.grid / 2)
                kb = [yw, yh, yw, yh]
            self.box_head.out.bias.copy_(torch.tensor(kb))

        self.init_prior = (prior, mw, mh)
        self.model_cfg = {"m_w": float(mw), "m_h": float(mh),
                          "prior": float(prior), "box_param": self.box_param,
                          "grid": int(self.grid)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != 3:
            raise ValueError(f"(B,3,H,W) bekleniyordu, sekil {tuple(x.shape)}")
        f = self.blocks(self.stem(x))
        return torch.cat([self.obj_head(f), self.box_head(f)], dim=1)

    @property
    def receptive_field(self) -> int:
        """Yerel teorik RF. Atlama Conv 6'dan sonra 8; her 3x3 conv 16d ekler."""
        rf, jump = 1, 1
        for stride in (1, 2, 1, 2, 1, 2):
            rf += 2 * jump
            jump *= stride
        for d1, d2 in self.DILATIONS:
            rf += 2 * d1 * jump
            rf += 2 * d2 * jump
        rf += 2 * 1 * jump
        return rf

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(m_w: float = DEFAULT_M_W,
                m_h: float = DEFAULT_M_H,
                prior: float = DEFAULT_PRIOR,
                device=None,
                box_param: str = "sigmoid") -> PlateNet:
    model = PlateNet(m_w=m_w, m_h=m_h, prior=prior, box_param=box_param)
    if device is not None:
        model = model.to(device)
    return model


def build_from_checkpoint(ck: dict, device=None) -> PlateNet:
    """Checkpoint sozlugunden DOGRU parametrizasyonla modeli kurar ve yukler.

    model_cfg yoksa (V3/V3.2 checkpoint'leri) "sigmoid" kabul edilir.
    Bias'lar state_dict'ten geldigi icin m_w/m_h yalniz bilgi amaclidir.
    """
    cfg = dict(ck.get("model_cfg") or {})
    net = build_model(m_w=cfg.get("m_w", DEFAULT_M_W),
                      m_h=cfg.get("m_h", DEFAULT_M_H),
                      prior=cfg.get("prior", DEFAULT_PRIOR),
                      box_param=cfg.get("box_param", "sigmoid"),
                      device=device)
    net.load_state_dict(ck["model"])          # strict: mimari uyusmazsa patlar
    return net


def decode_predictions(raw: torch.Tensor,
                       valid_mask: torch.Tensor | None = None,
                       score_thresh: float | None = None,
                       box_param: str = "sigmoid"):
    """Ham cikti -> (skor, kutu), tuvale gore normalize. V3 bolum 7.

    valid_mask verilirse DOLGU HUCRELERI once elenir. Sira:
    ham cikti -> maske -> skor esigi -> NMS. Maske NMS'ten sonra uygulanirsa
    dolguda cikan yuksek skorlu bir tahmin gercek plakayi bastirabilir.
    NMS burada YOK; ayri bir adim.

    box_param modelin parametrizasyonu olmali (net.box_param). Yanlis
    verilirse kutular sessizce yanlis cozulur.
    """
    if raw.dim() != 4 or raw.shape[1] != 5:
        raise ValueError(f"(B,5,G,G) bekleniyordu, sekil {tuple(raw.shape)}")

    B, _, G, _ = raw.shape
    score = torch.sigmoid(raw[:, CH_OBJ])

    out = []
    for b in range(B):
        keep = torch.ones((G, G), dtype=torch.bool, device=raw.device)
        if valid_mask is not None:
            keep &= valid_mask[b].to(raw.device)
        if score_thresh is not None:
            keep &= score[b] > score_thresh
        r, c = torch.where(keep)
        kutu = decode_boxes(raw[b, CH_DX:CH_H + 1, r, c].transpose(0, 1),
                            r, c, G, box_param)
        out.append((score[b, r, c], kutu))
    return out


# ------------------------------------------------------------------ testler

def _olu_parametreler(model):
    return [n for n, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]


def _relu_to_identity(mod: nn.Module):
    for ad, alt in mod.named_children():
        if isinstance(alt, nn.ReLU):
            setattr(mod, ad, nn.Identity())
        else:
            _relu_to_identity(alt)


def _test_shapes():
    m = PlateNet()
    x = torch.randn(2, 3, 960, 960)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 5, 120, 120), y.shape
    assert m.receptive_field == 349, m.receptive_field
    print(f"  (2,3,960,960) -> {tuple(y.shape)}   RF {m.receptive_field}   "
          f"parametre {m.num_parameters()/1e6:.2f} M")


def _test_stage_shapes():
    m = PlateNet()
    x = torch.randn(1, 3, 960, 960)
    with torch.no_grad():
        for i, blk in enumerate(m.stem, 1):
            x = blk(x)
            print(f"  Conv {i}: {x.shape[1]:>3} kanal  {x.shape[2]:>3} x {x.shape[2]}")
        assert x.shape == (1, 128, 120, 120)
        for blk in m.blocks:
            x = blk(x)
            assert x.shape == (1, 128, 120, 120)
        print(f"  3 residual blok sonrasi: {tuple(x.shape)}")


def _test_init_priors():
    m = PlateNet().eval()
    x = torch.randn(4, 3, 960, 960)
    with torch.no_grad():
        y = m(x)
    p_obj = torch.sigmoid(y[:, CH_OBJ]).mean().item()
    p_w = torch.sigmoid(y[:, CH_W]).mean().item()
    p_h = torch.sigmoid(y[:, CH_H]).mean().item()
    p_dx = torch.sigmoid(y[:, CH_DX]).mean().item()
    print(f"  objectness {p_obj:.4f} (hedef 0.0100)   "
          f"w {p_w:.4f} (0.1799)   h {p_h:.4f} (0.0378)   dx {p_dx:.4f} (0.5000)")
    assert abs(p_obj - 0.01) < 2e-3
    assert abs(p_w - DEFAULT_M_W) < 2e-2
    assert abs(p_h - DEFAULT_M_H) < 1e-2
    assert abs(p_dx - 0.5) < 4e-2


def _test_identity_blocks():
    """gamma=0 sayesinde residual bloklar baslangicta ReLU(girdi) olmali."""
    m = PlateNet().eval()
    x = torch.rand(1, 128, 24, 24)
    with torch.no_grad():
        y = m.blocks(x)
    fark = (y - x).abs().max().item()
    print(f"  blok cikti - girdi, en buyuk fark: {fark:.2e}")
    assert fark < 1e-5


def _test_backward():
    """ADIM 0: her residual blogun IC DALI gradyan ALMAZ. Zincir kurali geregi:
    norm2'nin gamma'si 0, yani ic dalin ciktisina gore turev 0, bu da
    conv2 -> norm1 -> conv1 boyunca sifir gider. Hata degil, zero-init
    residual numarasinin tanimi.

    norm2.weight'in KENDI gradyani sifir degil, yani ilk optimizer adiminda
    gamma sifirdan cikar ve ic dal uyanir. V3'un "gradyan ulastigini dogrula"
    kontrolu bu yuzden adim 0'da degil, bir adimdan SONRA yapilmali.
    """
    torch.manual_seed(0)
    m = PlateNet()
    x = torch.randn(1, 3, 960, 960)

    m(x).sum().backward()
    olu = _olu_parametreler(m)
    ic_dal = {f"blocks.{i}.{ad}"
              for i in range(3)
              for ad in ("conv1.weight", "norm1.weight", "norm1.bias",
                         "conv2.weight")}
    assert set(olu) == ic_dal, set(olu) ^ ic_dal
    for i in range(3):
        assert m.blocks[i].norm2.weight.grad.abs().sum() > 0
    print(f"  adim 0 : ic dal gradyan almiyor ({len(olu)} parametre), "
          f"gamma gradyan aliyor  -> beklenen")

    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    opt.step()
    opt.zero_grad(set_to_none=True)
    for i in range(3):
        assert m.blocks[i].norm2.weight.abs().sum() > 0

    m(x).sum().backward()
    olu2 = _olu_parametreler(m)
    print(f"  adim 1 : gradyan ulasmayan parametre {len(olu2)}"
          + (f"  -> {olu2}" if olu2 else ""))
    assert not olu2


def _test_decode():
    m = PlateNet().eval()
    x = torch.randn(2, 3, 960, 960)
    with torch.no_grad():
        y = m(x)
    mask = torch.zeros(2, 120, 120, dtype=torch.bool)
    mask[:, 15:105, :] = True

    hepsi = decode_predictions(y)
    maskeli = decode_predictions(y, valid_mask=mask)
    esikli = decode_predictions(y, valid_mask=mask, score_thresh=0.05)
    assert hepsi[0][1].shape == (14400, 4)
    assert maskeli[0][1].shape == (10800, 4)
    assert esikli[0][1].shape[0] < 10800
    b = maskeli[0][1]
    assert (b[:, 0] >= 0).all() and (b[:, 0] <= 1).all()
    print(f"  cozumleme: hepsi {hepsi[0][1].shape[0]}  "
          f"maskeli {maskeli[0][1].shape[0]}  skor>0.05 {esikli[0][1].shape[0]}")


def _test_receptive_field_empirical():
    """RF'yi gradyanla olcer. GN butun uzamsal konumlari birbirine bagladigi
    icin olcum norm='none' ile, ReLU'lar kaldirilarak yapilir."""
    m = PlateNet(norm="none").eval()
    _relu_to_identity(m)
    for p in m.parameters():
        p.requires_grad_(False)

    S = 512
    x = torch.randn(1, 3, S, S, requires_grad=True)
    y = m(x)
    G = y.shape[-1]
    y[0, CH_W, G // 2, G // 2].backward()

    g = x.grad.abs().sum(dim=(0, 1))
    nz = torch.nonzero(g > 0)
    h = int(nz[:, 0].max() - nz[:, 0].min() + 1)
    w = int(nz[:, 1].max() - nz[:, 1].min() + 1)
    print(f"  olculen RF: {h} x {w}   (teorik 349)")
    assert h == 349 and w == 349, (h, w)


def _test_decode_esdegerlik():
    """decode_boxes('sigmoid') V3'teki elle yazilmis formulle birebir ayni olmali."""
    torch.manual_seed(1)
    raw = torch.randn(2, 5, 120, 120)
    d = decode_predictions(raw, box_param="sigmoid")
    s = torch.sigmoid(raw[:, 1:])
    G = 120
    rows = torch.arange(G).view(G, 1).expand(G, G).reshape(-1)
    cols = torch.arange(G).view(1, G).expand(G, G).reshape(-1)
    for b in range(2):
        eski = torch.stack([(cols + s[b, 0].reshape(-1)) / G,
                            (rows + s[b, 1].reshape(-1)) / G,
                            s[b, 2].reshape(-1), s[b, 3].reshape(-1)], 1)
        assert torch.allclose(d[b][1], eski, atol=1e-6)
    print("  sigmoid cozumleme V3 formuluyle birebir")


def _test_ltrb():
    """ltrb: baslangicta her hucre kendi merkezinde medyan kutu; uzak hucre
    kutunun tamamini ifade edebilir; checkpoint'ten dogru kurulur."""
    m = PlateNet(box_param="ltrb").eval()
    x = torch.randn(1, 3, 960, 960)
    with torch.no_grad():
        y = m(x)
    sk, kt = decode_predictions(y, box_param="ltrb")[0]
    G = 120
    r = torch.arange(G).view(G, 1).expand(G, G).reshape(-1).float()
    c = torch.arange(G).view(1, G).expand(G, G).reshape(-1).float()
    assert (kt[:, 0] - (c + 0.5) / G).abs().max() < 2e-3          # merkez = hucre merkezi
    assert (kt[:, 1] - (r + 0.5) / G).abs().max() < 2e-3
    assert abs(kt[:, 2].mean().item() - DEFAULT_M_W) < 3e-3
    assert abs(kt[:, 3].mean().item() - DEFAULT_M_H) < 3e-3

    # uzak hucreden (merkezin 5 hucre solu) bilinen bir kutuyu ifade et
    hedef = torch.tensor([[0.5, 0.5, 0.16, 0.035]])
    rr, cc = torch.tensor([60]), torch.tensor([55])
    ax, ay = (55 + 0.5) / G, (60 + 0.5) / G
    lft = (ax - (0.5 - 0.08)) * G
    rgt = ((0.5 + 0.08) - ax) * G
    t = (ay - (0.5 - 0.0175)) * G
    bt = ((0.5 + 0.0175) - ay) * G
    hamm = torch.tensor([[_softplus_inv(v) for v in (lft, t, rgt, bt)]])
    k = decode_boxes(hamm, rr, cc, G, "ltrb")
    assert torch.allclose(k, hedef, atol=1e-5), k

    # checkpoint gidis-donus: model_cfg ile dogru parametrizasyon
    ck = {"model": m.state_dict(), "model_cfg": m.model_cfg}
    m2 = build_from_checkpoint(ck).eval()
    assert m2.box_param == "ltrb"
    with torch.no_grad():
        assert torch.equal(m2(x), y)
    # eski checkpoint (model_cfg yok) -> sigmoid
    eski = PlateNet()
    assert build_from_checkpoint({"model": eski.state_dict()}).box_param == "sigmoid"
    print("  ltrb: baslangic kutusu hucre merkezinde ve medyan boyutta; "
          "uzak hucre kutuyu ifade ediyor; checkpoint gidis-donus dogru")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("\n[0a] Cozumleme esdegerligi")
    _test_decode_esdegerlik()
    print("\n[0b] ltrb parametrizasyonu")
    _test_ltrb()
    print("\n[1] Sekiller")
    _test_shapes()
    print("\n[2] Katman katman")
    _test_stage_shapes()
    print("\n[3] Baslangic tahminleri")
    _test_init_priors()
    print("\n[4] Bloklar baslangicta kimlik")
    _test_identity_blocks()
    print("\n[5] Backward")
    _test_backward()
    print("\n[6] Cozumleme")
    _test_decode()
    print("\n[7] Receptive field, olculmus")
    _test_receptive_field_empirical()
    print("\nTUM KONTROLLER GECTI\n")
