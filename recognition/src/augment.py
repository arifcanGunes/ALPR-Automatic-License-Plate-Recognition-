# OCR augmentation: uint8 (h, w) gri resim alır, uint8 (h, w) döndürür.
# Sıra: margin -> tek warp (oran + döndürme/shear/perspektif) -> küçült/büyüt -> bulanıklık
#       -> fotometrik -> gürültü -> JPEG. Dolgu grisi ve sol kaydırma Dataset'te yapılıyor.
import math
import random

import cv2
import numpy as np

import config

# Varsayılanlar son modelin eğitildiği değerlerdir:
#   autoria -> Aşama 1, stage1_minw80_geo (Deney B)
#   tr      -> Aşama 2, çapraz doğrulama ve stage2_final
PROFILES = {
    # AUTO.RIA: sıfır marjlı, oranı ~4.6 -> TR kırpıntılarına benzetmek için güçlü geometri
    'autoria': {
        'margin_tb': (-0.04, 0.18),   # üst/alt, yüksekliğin oranı (negatif = kırp)
        'margin_left': (-0.03, 0.10), # genişliğin oranı (solda AB şeridi var, kırpmak güvenli)
        'margin_right': (-0.01, 0.10),# son karakter kenara yakın, az kırp
        'aspect_p': 0.8,
        'aspect_mode': 'target',      # hedef oran seç, sadece sıkıştır
        'aspect_target': (1.2, 4.0),   # Mete %1: 1.12, test %5: 1.65; dar olanlar Dataset'te MIN_W'ye gerilir
        'aspect_min_scale': 0.25,     # 0.4 iken oran 1.6-1.8'in altına inemiyordu
        'warp_p': 0.6,
        'rotate_deg': 10.0,           # Deney B: ±5/±8/%4 -> ±10/±15/%8, Mete %90 -> %96
        'shear_deg': 15.0,
        'perspective': 0.08,
        'down_min_h': 14,             # sıfır marjlı: 14 px'te karakter ~10 px
    },
    # TR (kendi set / fine-tune): zaten doğru oran ve marjda -> hafif geometri
    'tr': {
        'margin_tb': (-0.06, 0.05),
        'margin_left': (-0.02, 0.04),
        'margin_right': (-0.02, 0.04),
        'aspect_p': 0.4,
        'aspect_mode': 'stretch',     # oranı hafifçe esnet
        'aspect_stretch': (0.85, 1.15),
        'warp_p': 0.4,
        'rotate_deg': 3.0,            # kırpıntılar zaten gerçek açılarla geliyor, hafif yeter
        'shear_deg': 5.0,
        'perspective': 0.03,
        'down_min_h': 20,             # marjlı TR kırpıntısı: karakter yüksekliğin ~%60'ı
    },
}

# Kalite ve fotometrik ayarlar iki profilde ortak
COMMON = {
    'fill_gray': (30, 140),       # düz dolgu rengi
    'down_p': 0.4,
    'down_scale': (0.4, 1.0),
    'down_skip_h': 16,            # bundan küçük/eşit resimde küçültme yok
    'blur_p': 0.3,
    'blur_motion_share': 0.3,     # bulanıklığın bu kadarı hareket bulanıklığı
    'blur_sigma': (0.3, 1.2),     # 32 px yükseklik birimiyle
    'motion_len': (3.0, 5.0),     # 32 px yükseklik birimiyle
    'motion_angle': 20.0,         # yataydan ± derece
    'brightness_p': 0.5,
    'brightness': (0.75, 1.25),
    'contrast_p': 0.5,
    'contrast': (0.6, 1.4),
    'gamma_p': 0.5,
    'gamma': (0.7, 1.5),
    'noise_p': 0.2,
    'noise_sigma': (0.0, 8.0),
    'jpeg_p': 0.3,
    'jpeg_quality': (30, 90),
}


class Augment:
    def __init__(self, profile='autoria', **overrides):
        """overrides: deney için tek tek ayar, ör. Augment('autoria', rotate_deg=10, shear_deg=15)."""
        if profile not in PROFILES:
            raise ValueError(f'bilinmeyen profil: {profile}, seçenekler: {list(PROFILES)}')
        self.profile = profile
        self.p = {**COMMON, **PROFILES[profile]}
        unknown = set(overrides) - set(self.p)
        if unknown:
            raise ValueError(f'bilinmeyen ayar: {sorted(unknown)}')
        self.p.update(overrides)
        self.overrides = overrides

    def __call__(self, img):
        assert img.dtype == np.uint8 and img.ndim == 2, 'uint8 (h, w) bekleniyor'
        # Kenar dolgusu: yarı yarıya kenar uzatma / düz gri; margin ve warp aynı dolguyu kullanır
        if random.random() < 0.5:
            border = (cv2.BORDER_REPLICATE, 0)
        else:
            border = (cv2.BORDER_CONSTANT, random.randint(*self.p['fill_gray']))

        img = self._margins(img, border)
        img = self._warp(img, border)
        img = self._downscale(img)
        img = self._blur(img)

        x = img.astype(np.float32)
        x = self._photometric(x)
        if random.random() < self.p['noise_p']:
            x += np.random.normal(0.0, random.uniform(*self.p['noise_sigma']), x.shape).astype(np.float32)
        img = np.clip(x, 0, 255).astype(np.uint8)

        if random.random() < self.p['jpeg_p']:
            quality = random.randint(*self.p['jpeg_quality'])
            ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        return img

    # ---------------- geometri ----------------
    def _margins(self, img, border):
        """İşaretli margin: negatif kenarı kırpar, pozitif kenara dolgu ekler."""
        h, w = img.shape
        top = int(round(random.uniform(*self.p['margin_tb']) * h))
        bottom = int(round(random.uniform(*self.p['margin_tb']) * h))
        left = int(round(random.uniform(*self.p['margin_left']) * w))
        right = int(round(random.uniform(*self.p['margin_right']) * w))

        # önce kırp (en az yarısı kalsın diye güvenlik sınırı)
        y0, y1 = max(0, -top), h - max(0, -bottom)
        x0, x1 = max(0, -left), w - max(0, -right)
        if y1 - y0 >= h // 2 and x1 - x0 >= w // 2:
            img = img[y0:y1, x0:x1]

        # sonra doldur
        pads = [max(0, top), max(0, bottom), max(0, left), max(0, right)]
        if any(pads):
            mode, value = border
            img = cv2.copyMakeBorder(img, *pads, mode, value=value)
        return img

    def _aspect_scale(self, h, w):
        if random.random() >= self.p['aspect_p']:
            return 1.0
        if self.p['aspect_mode'] == 'target':
            target = random.uniform(*self.p['aspect_target'])
            return max(self.p['aspect_min_scale'], min(1.0, target / (w / h)))
        return random.uniform(*self.p['aspect_stretch'])

    def _warp(self, img, border):
        """Oran ölçeği + döndürme + shear + perspektif tek perspectiveTransform'da.
        Tuval dönüşmüş köşeleri kapsayacak şekilde genişler, karakter kesilmez."""
        h, w = img.shape
        sx = self._aspect_scale(h, w)
        do_warp = random.random() < self.p['warp_p']
        if sx == 1.0 and not do_warp:
            return img

        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        pts = src.copy()
        pts[:, 0] *= sx
        new_w = w * sx

        if do_warp:
            cx, cy = new_w / 2, h / 2
            angle = math.radians(random.uniform(-self.p['rotate_deg'], self.p['rotate_deg']))
            shear = math.tan(math.radians(random.uniform(-self.p['shear_deg'], self.p['shear_deg'])))
            rel = pts - [cx, cy]
            rel[:, 0] += shear * rel[:, 1]                       # yatay shear
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            rel = np.stack([cos_a * rel[:, 0] - sin_a * rel[:, 1],
                            sin_a * rel[:, 0] + cos_a * rel[:, 1]], axis=1)
            pts = rel + [cx, cy]
            # perspektif: her köşe kendi ekseninin boyutuna göre oynar
            per = self.p['perspective']
            pts[:, 0] += np.random.uniform(-per, per, 4) * new_w
            pts[:, 1] += np.random.uniform(-per, per, 4) * h

        pts -= pts.min(axis=0)                                   # tuvali köşelere göre kaydır
        out_w = max(2, int(math.ceil(pts[:, 0].max())))
        out_h = max(2, int(math.ceil(pts[:, 1].max())))
        matrix = cv2.getPerspectiveTransform(src, pts.astype(np.float32))
        mode, value = border
        interpolation = cv2.INTER_AREA if sx < 0.8 and not do_warp else cv2.INTER_LINEAR
        return cv2.warpPerspective(img, matrix, (out_w, out_h), flags=interpolation,
                                   borderMode=mode, borderValue=value)

    # ---------------- kalite ----------------
    def _downscale(self, img):
        h, w = img.shape
        if h <= self.p['down_skip_h'] or random.random() >= self.p['down_p']:
            return img
        mid_h = max(self.p['down_min_h'], int(round(h * random.uniform(*self.p['down_scale']))))
        if mid_h >= h:
            return img
        mid_w = max(2, int(round(w * mid_h / h)))
        small = cv2.resize(img, (mid_w, mid_h), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def _blur(self, img):
        """Şiddet 32 px yükseklik birimiyle. Dar kırpıntı Dataset'te MIN_W'ye yatay gerileceği için
        yatay bulanıklık germe oranına bölünür; yoksa gerilince 2-3 kat büyüyüp yazıyı siler."""
        if random.random() >= self.p['blur_p']:
            return img
        h, w = img.shape
        k = h / 32.0                                             # 32 px birimine göre ölçek
        stretch = max(1.0, config.MIN_W / max(1.0, w * 32.0 / h))   # Dataset'teki yatay germe
        if random.random() >= self.p['blur_motion_share']:
            sigma = random.uniform(*self.p['blur_sigma']) * k
            return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma / stretch, sigmaY=sigma)
        length = max(2.0, random.uniform(*self.p['motion_len']) * k)
        angle = math.radians(random.uniform(-self.p['motion_angle'], self.p['motion_angle']))
        dx = math.cos(angle) * (length - 1) / 2 / stretch
        dy = math.sin(angle) * (length - 1) / 2
        size = 2 * int(math.ceil(max(abs(dx), abs(dy)))) + 1
        kernel = np.zeros((size, size), np.float32)
        c = size // 2
        cv2.line(kernel, (int(round(c - dx)), int(round(c - dy))),
                 (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
        kernel /= kernel.sum()
        return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)

    # ---------------- fotometrik (float32 üzerinde) ----------------
    def _photometric(self, x):
        if random.random() < self.p['brightness_p']:
            x *= random.uniform(*self.p['brightness'])
        if random.random() < self.p['contrast_p']:
            mean = float(x.mean())
            x = mean + (x - mean) * random.uniform(*self.p['contrast'])
        if random.random() < self.p['gamma_p']:
            x = np.clip(x, 0, 255)
            x = 255.0 * (x / 255.0) ** random.uniform(*self.p['gamma'])
        return x
