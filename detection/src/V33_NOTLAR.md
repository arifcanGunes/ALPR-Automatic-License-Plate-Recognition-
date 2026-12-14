# V3.3 değişiklik notları

Orijinal kod: `Desktop/src_yedek_20261123/` (dokunulmadı).

## Eğitimden önce yapılması gerekenler

1. **Önbelleği yeniden kur.** Veri yeniden bölündü; eski önbelleğin parmak izi tutmaz ve hata verir:
   ```python
   cache.build(D, '/content/lb_cache', force=True)
   ```
2. **Eski eşikleri kullanma.** `infer.py`'deki skor eşiği (0.15) eski modele ait. Yeni modelde `eval.rapor(...)` çıktısındaki eşik taramasından val üzerinde yeniden seç.

## Eğitim

```python
import train, augment
h = train.fit(D, out_dir='.../runs/v33', epochs=60,
              augment=augment.Augment(), objectness='qfl',
              cache_dir='/content/lb_cache')
```

`fit` varsayılanları (V3.3): `assign='center'`, `box_param='ltrb'` (otomatik seçilir), `ignore_inner=False` (True yanlış pozitif üretti; aşağıya bak), `max_radius_cells=(5, 2)`, `ema=True`, `monitor='val_ap5095'`, `box_bias='train'`.
`objectness` varsayılanı hâlâ `'focal'`; V3.2'deki gibi QFL istiyorsan `objectness='qfl'` ver.

### Ablasyon (her biri ayrı koşu, aynı seed)

| Koşu | Ayar |
|---|---|
| V3 başlangıç (yeni veri) | `assign='single', ema=False, augment=augment.Augment(aci_dagilimi='uniform', kutu_yontemi='kose', max_plaka_px=None, antialias=False)` |
| + EMA | yukarıdaki + `ema=True` |
| + yeni artırma | `augment=augment.Augment()` |
| + çok hücreli atama | `assign='center'` (box_param otomatik `ltrb`) |

Not: `assign='single'` koşularında da kutu bias'ı artık train verisinden gelir (`box_bias=None` ile eski sabitler kullanılır) ve en iyi checkpoint AP@0.5:0.95'e göre seçilir.

## Ne değişti (dosya bazında)

- **letterbox.py**
  - Yeni: `assign_cells` (single/center, çakışma kuralları, `max_radius_cells`; çok basık kutuda anchor'u kutu dışında kalan merkez hücresi, içte aday varsa atlanır), `inner_mask`, `meta_for_size`, `image_size`.
  - `letterbox()` artık `meta_for_size` kullanıyor; davranış birebir aynı.
- **model.py**
  - `box_param`: `'sigmoid'` (V3) veya `'ltrb'` (hücre merkezinden kenarlara softplus uzaklık).
  - Ortak `decode_boxes`; `build_from_checkpoint` (`model_cfg` okur, eski checkpoint → sigmoid).
- **dataset.py**
  - Hedef kanalları 1–4 artık **gerçek kutu** `[xc, yc, w, h]`.
  - `assign`, `radius`, `ignore_inner`, `max_radius_cells` parametreleri; yeni `ignore_mask` çıktısı.
  - `ornek["boxes"]` artık bütün gerçek kutular. `train_box_bias` görüntüyü çözmüyor.
- **loss.py**
  - Tahmini `model.decode_boxes` ile çözüyor; `box_param` ve `ignore_mask` destekliyor.
  - `npos` = pozitif hücre sayısı.
- **augment.py**
  - Kırpılmış normal açılar (roll σ6, yaw σ10, shear σ2, pitch σ6).
  - Eğik kutularda (oran < 3) köşe ve elips kutusunun 0.5 karışımı; plaka genişliğine göre ölçek sınırı (320 px; dönüşüm sonrası aşan kutular reddediliyor); küçültmede anti-alias.
  - Çakışma kontrolü dataset'in atama kuralıyla aynı.
- **eval.py / overfit.py / train.validate**
  - Gerçek kutular `ornek["boxes"]`'tan alınıyor (çok hücreli atamada hedef tensöründen çözmek her plakayı çoğaltırdı).
  - Tahminler modelin kendi parametrizasyonuyla çözülüyor; top-k eklendi.
- **train.py**
  - EMA, AP@0.5:0.95 ile en iyi model seçimi, train'den kutu bias'ı.
  - GN/bias parametreleri weight decay dışında, `random.seed`.
  - Düzeltilmiş `resume` (en iyi değer, geçmiş, sabır sayacı, EMA, RNG). `box_param` checkpoint ile uyuşmazsa ya da checkpoint V3.3 öncesine aitse açık bir hata veriyor (sessiz bozulma yerine).
- **infer.py**: `build_from_checkpoint` ve doğru decode; eşik uyarısı eklendi.
- **ema.py**: yeni modül.
- **test_v33.py**: gerçek veriyle entegrasyon testi.
- **cache.py**: dokümanlar güncellendi.

## Doğrulama: gerçek görüntülerde ezberleme (4 train görüntüsü, 5 plaka, 250 adım, CPU)

| Kurulum | Kayıp | Eğitim IoU | Recall | Yanlış pozitif (eşik 0.10 / 0.50 / 0.90) |
|---|---|---|---|---|
| single + sigmoid + focal (V3 yolu) | 5.23 → 0.12 | 0.976 | 1.00 | 0 / 0 / 0 |
| center + ltrb + focal, ignore_inner=True | 4.51 → 0.15 | 0.971 | 1.00 | 6 / 3 / 0 |
| center + ltrb + QFL, ignore_inner=True | 3.60 → 0.17 | 0.967 | 1.00* | 4 / 0 / 0 |
| **center + ltrb + focal, ignore_inner=False** (varsayılan) | 4.51 → 0.19 | 0.961 | 1.00 | **0 / 0 / 0** |

\* QFL'de skor IoU'yu tahmin ettiği için 0.90 eşiğinde recall 0.60'a düşüyor; bu beklenen davranış. QFL'li modelde eşiği val üzerinde seç.

Sonuç: değişikliklerden sonra eski yol (V3) kusursuz çalışıyor. Çok hücreli yol da ezberliyor. `ignore_inner=True` yanlış pozitif ürettiği için varsayılan False.

Not: Ezberleme testi doğruluk testi değil, zincirin tutarlılık testidir. Asıl karşılaştırma tam eğitimde val AP@0.5:0.95 ile yapılmalı.

## Testler

```
cd src
python letterbox.py ; python model.py ; python loss.py ; python augment.py
python ema.py ; python eval.py ; python infer.py ; python yedek.py
python overfit.py ; python train.py
python test_v33.py        # gerçek veriyle
```
