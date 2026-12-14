# Model 1: Türk plakası tespiti

Sahne fotoğrafında plakaları bulan tek sınıflı bir dedektör. **Sıfırdan eğitildi**: önceden eğitilmiş ağırlık,
hazır mimari ya da tespit kütüphanesi (Ultralytics vb.) yok; model, kayıp, artırma, eğitim ve değerlendirme saf
PyTorch ile bu klasörde yazıldı.

Çıktı, orijinal fotoğraf pikselinde plaka kutuları ve skorlarıdır. Kutular Model 2'ye (`../recognition`)
kırpılıp okunmak üzere verilir.

```
fotoğraf → letterbox 960×960 → CNN → 120×120 ızgara (skor + kutu) → maske → eşik → NMS → piksel kutuları
```

## Sonuçlar

Kullanılan model: `v33_C` (çok hücreli atama, `ltrb` kutu, QFL, EMA), en iyi epoch 23.

| | AP@0.5 | AP@0.5:0.95 | 0.50 eşiğinde |
|---|---|---|---|
| Val (259 plaka) | 0.969 | 0.773 | recall 0.958, precision 0.984, F1 0.971, 4 FP |
| **Test (256 plaka)** | **0.994** | **0.773** | **recall 0.977, precision 0.980, F1 0.978, 5 FP** |

- **Skor eşiği 0.50**, val'deki en iyi F1'e göre seçildi. NMS IoU eşiği 0.5.
- **Test seti yalnızca bir kez** çalıştırıldı; model ve eşik seçimi tamamen val'de yapıldı. Test'te en iyi F1 de
  0.50'de çıktı ve AP@0.5:0.95 val ile aynı (0.7728 / 0.7729).
- Test'te kaçan 6 plakanın hepsi 100 px'ten dar; 100 px'ten geniş 200 plakanın tamamı bulundu.
- Test AP@0.5'in val'den yüksek olması set içeriğinden: test'te 50 px'ten dar plaka 4, val'de 10.

**Karşılaştırma (val AP@0.5:0.95):**

| Model | Tam val | V3.2'nin görmediği 198 val görüntüsü |
|---|---|---|
| V3.2 (tek hücre, eski etiketler) | 0.756* | 0.697 |
| V3.3 B (tek hücre) | 0.743 | 0.719 |
| **V3.3 C (çok hücre)** | **0.773** | **0.753** |

\* V3.2 eski bölmeyle eğitildiği için yeni val'in 52 görüntüsünü eğitimde görmüştü; adil karşılaştırma sağ sütun.
B ile C arasındaki tek fark atama yöntemi; kazanç kutu sıkılığından geliyor (IoU 0.884 → 0.909).

## Model

| | |
|---|---|
| Girdi | Letterbox ile 960×960, en-boy oranı korunur, dolgu rengi 114. Dolgu hücreleri kayba girmez (`valid_mask`). |
| Gövde | 6 konvolüsyon (3×3, GroupNorm, ReLU; üç kez stride 2: 960 → 120) + 3 genişletilmiş (dilated) residual blok, 128 kanal. Teorik alıcı alan 349 px. |
| Başlık | 120×120 ızgara, stride 8. İki ayrı dal: skor (1 kanal) ve kutu (4 kanal, `ltrb`: hücre merkezinden dört kenara softplus uzaklık). |
| Atama | `center`: plaka merkezinin çevresindeki hücreler pozitif (kutu boyutunun %50'si, en fazla 5×2 hücre). Plaka başına ortalama ~20 hücre. |
| Kayıp | QFL (β = 2, hedef = hücrenin kutusunun IoU'su) + 5 × CIoU. Pozitif hücre sayısına normalize. |
| Boyut | 1,326,293 parametre · 24.8 GMAC (960×960, tek görüntü) · checkpoint ~20 MB (EMA + ham ağırlık + optimizer durumu) |

Skor "kutu ne kadar iyi oturdu" tahminidir (QFL); iyi kutuda bile ~0.9 civarında kalır.

## Eğitim

| | |
|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 (GroupNorm ve bias hariç) |
| Takvim | 500 adım doğrusal ısınma, ardından kosinüsle lr'nin %1'ine; 40 epoch planı |
| Batch | 8, AMP, gradyan kırpma 10 |
| EMA | decay 0.9984, ısınma τ 626 adım (toplam adımın %5'i); doğrulama ve kayıt EMA ağırlıklarıyla |
| Model seçimi | val AP@0.5:0.95 her epoch; sabır 15. En iyi epoch 23, epoch 38'de erken durdu |
| Süre | Colab GPU'da epoch başına ~30 sn hesap, tepe bellek 8.4 GB (letterbox önbelleğiyle) |

**Artırma** (yalnız train): yatay aynalama (p 0.5); tek bileşik homografi (p 0.5) — ölçek 0.5–1.8 ama artırılmış
plaka genişliği en fazla 320 px, açılar kırpılmış normal dağılımdan (roll σ 6°, yaw σ 10°, pitch σ 6°, shear σ 2°),
eğik kutularda köşe/elips karışımı, küçültmede anti-alias; renk (p 0.5, 0.6–1.4). Kısmen kadraj dışına taşan kutu
üreten dönüşüm reddedilir. Açı dağılımı ölçülerek seçildi: eğitimde görülen kutuların en-boy medyanı 3.99, val'de
4.30 (eski düzgün dağılımla 2.2).

Eğik plakalar V3.1'den beri artırmada; çıkarımda düz karede bulunamayan güçlü eğik plakalar için `yedek.py`
kareyi birkaç açıyla döndürüp yeniden arar.

## Veri

| | Train | Val | Test |
|---|---|---|---|
| Görüntü | 2498 | 250 | 250 |
| Plaka | 2633 | 259 | 256 |

Kaynaklar (dosya adından ayırt edilir):

- **Sayı adlı 1897 görüntü:** Asıl tespit veri seti,
  [`smaildurcan/turkish-license-plate-dataset`](https://www.kaggle.com/datasets/smaildurcan/turkish-license-plate-dataset).
  Hazırlıkta EXIF yönü 388 fotoğrafta kalıcı olarak uygulandı, benzer kareler ayıklandı (dedup) ve uzun kenar
  1280 px'e indirildi.
- **Plaka adlı 857 görüntü** (`34ABC123_34472866.jpg`): Türk plakalı ek fotoğraflar (platesmania.com).
- **`ocr_` önekli 244 görüntü:** Hacettepe Üniversitesi *Turkish License Plate 250* setinin sahne fotoğrafları
  ([Zenodo](https://zenodo.org/records/23369685)). Model 1'in train/val/test'ine dağıtıldı; bu yüzden iki modelin
  uçtan uca doğruluğu bu sette ölçülmedi.

Görüntüler bu repoda yok; her kaynağın kendi lisansı geçerlidir.

**Etiket ve bölme düzeltmeleri** (V3.3 öncesi, `data_prep/03_split_check.ipynb`):

- 3148 kutunun hepsi gözden geçirildi; **696 kutu sıkılaştırıldı** (çoğu plakadan bağımsız sabit bir şablonla
  çizilmişti, alttaki bayi şeridini içine alıyordu). Kural: kutu, plakanın dış çerçevesini kapsayan en küçük
  dikdörtgen; OCR payı etikete değil koda eklenir.
- Eski bölmede val ve test'in ~%45'i train'deki araçların başka fotoğraflarıydı. Veri **plaka bazında** yeniden
  bölündü (212 görüntü taşındı): plaka sızıntısı 0, split'ler arası birebir kopya 0.
- 5 yabancı/özel plaka (Fransız, Gürcistan vb.) fotoğrafta gerçekten olduğu için etiketli bırakıldı.

## Model 2 ile bağlantı

- **Arayüz:** `infer.Dedektor(ckpt, score_thresh=0.50).tahmin(foto)` → tespit listesi. Her tespitte `skor`,
  `kutu_px` ve `genislik_px`.
- **Kutu biçimi:** `kutu_px = [x0, y0, x1, y1]`, orijinal fotoğraf pikselinde (sol-üst ve sağ-alt köşe);
  `genislik_px = x1 - x0`.
- **Kırpma payı:** Model 2, kutuyu kenar başına yatayda genişliğin %10'u, dikeyde yüksekliğin %20'si kadar
  genişletip kırpılmış plakalarla eğitildi ve kırpmayı kendisi yapar. `infer.kirp`'in varsayılan payı iki eksende
  %10'dur; Model 2'ye kırpım vermek için kullanılırsa pay buna göre ayarlanmalı.
- İki projede aynı adlı modüller var (`dataset.py`, `model.py`, `config.py` ...); Model 1 ayrı bir Python
  sürecinde çalıştırılmalı.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
```

Ağırlıklar GitHub Releases'tan indirilip `weights/v33_C/best.pt` olarak konur.

```python
import sys
sys.path.insert(0, 'src')
import infer

det = infer.Dedektor('weights/v33_C/best.pt', score_thresh=0.50)   # eşiği açıkça ver
for t in det.tahmin('foto.jpg'):
    print(round(t['skor'], 3), t['kutu_px'])
infer.ciz('foto.jpg', det.tahmin('foto.jpg'))
```

`src/config.py`'deki varsayılan skor eşiği (0.15) eski V3 modeline aittir; v33_C ile `score_thresh=0.50`
verilmezse çok sayıda yanlış pozitif çıkar.

Komut satırından:

```bash
cd src
python infer.py ../weights/v33_C/best.pt foto.jpg --skor 0.50 --ciz ../cizimler
```

**Yollar** `src/config.py`'dedir; Colab + Drive varsayılanları ortam değişkenleriyle değiştirilebilir:
`ALPR_ROOT`, `ALPR_DATA`, `ALPR_DATA_ZIP`, `ALPR_MANIFEST`, `ALPR_CACHE`, `ALPR_RUNS`, `ALPR_CKPT`.

**Testler:** her modül kendi testini içerir (`python loss.py`, `python model.py`, ...). Gerçek veriyle tutarlılık
kontrolü: `python veri_kontrol_v33.py VERI_KLASORU`.

## Klasörler ve çalıştırma sırası

```
detection/
├── src/                  model, kayıp, artırma, eğitim, değerlendirme, çıkarım
│   ├── config.py         yollar ve dağıtım sabitleri
│   ├── letterbox.py      960×960 letterbox, hücre ataması, geçerlilik maskesi
│   ├── dataset.py        Dataset, hedef tensörü, DataLoader
│   ├── augment.py        artırma
│   ├── cache.py          letterbox önbelleği
│   ├── model.py          PlateNet, kutu çözümleme
│   ├── loss.py           QFL / focal + CIoU
│   ├── ema.py            ağırlıkların hareketli ortalaması
│   ├── train.py          eğitim döngüsü
│   ├── overfit.py        NMS, hızlı değerlendirme, ezberleme testi
│   ├── eval.py           AP@0.5, AP@0.5:0.95, eşik taraması, grup raporu
│   ├── infer.py          çıkarım (Dedektor), kırpma, çizim
│   ├── yedek.py          eğik plakalar için döndürerek arama
│   ├── veri_kontrol_v33.py  gerçek veriyle entegrasyon testi
│   └── V33_NOTLAR.md     V3.3 değişiklikleri ve ayarları
├── data_prep/
│   ├── 01_dataset_audit.ipynb     eşleşme, kopya, EXIF, etiket ve ızgara kontrolü
│   ├── 02_letterbox_check.ipynb   letterbox gidiş-dönüş, maske, plaka genişlikleri
│   └── 03_split_check.ipynb       manifest ve plaka sızıntısı kontrolü
├── eda/
│   └── eda.ipynb                  plaka boyutu ve oranı, kaynaklar, görüntü yönü
└── notebooks/
    ├── 01_train.ipynb             testler, önbellek, B ve C eğitimi
    ├── 02_evaluate.ipynb          val raporları, eşik, V3.2 karşılaştırması, test (bir kez)
    └── 03_inference.ipynb         çıkarım, kırpma, döndürerek arama, model boyutu
```

Sıra: `data_prep/01–03` → `eda/eda.ipynb` → `notebooks/01_train` → `02_evaluate` → `03_inference`.
Notebook'lar Colab içindir: Drive'ı bağlar, `dataset.zip`'i `/content`'e açar, `src/`'yi yola ekler.

## Bilinen zayıflıklar

- **50 px'ten dar plakalar:** val'de 10 plakanın 3'ü bulunuyor. 960 girişte 12 px'ten kısa kalıyorlar (stride 8
  ızgarada 1.5 hücreden az); OCR için de sınırda.
- **Plakaya benzeyen yazılar:** beyaz zemin üzerinde siyah harfli levhalar (ör. tır üstündeki "SERIN") yüksek skorla
  plaka sanılabilir. Eğitim setinde bu tür zor negatif az. Pratik çözüm, OCR sonrası Türk plaka formatı kontrolü.
- **Küçük ve kirli plakalar** (ör. 45×10 px) bulunamayabilir.
- 8 px'ten basık kutularda merkez hücre kutuyu `ltrb` ile tam ifade edemiyor (train'de 39 kutu, val/test'te yok).
- Daha fazla epoch'la `resume` yapılırsa lr sıçrar (kosinüs takvimi toplam adıma göre kurulu); uzun eğitim
  sıfırdan yapılmalı.
- Model veri sınırına dayanmış görünüyor (train kaybı inerken val sabit). En büyük kazanç muhtemelen daha fazla
  veriden, özellikle küçük ve uzaktan çekilmiş plakalardan gelir.

## Geçmiş

| Sürüm | Değişiklik |
|---|---|
| V3 | Sıfırdan tasarım: letterbox 960, stride 8, tek hücre ataması, focal + CIoU. 1897 görüntü. |
| V3.1 | Eğik plakalar için döndürme/kayma artırması, döndürerek arama (`yedek.py`), Türk plakalı ek veri. |
| V3.2 | Skor için Quality Focal Loss, daha geniş ölçek ve renk artırması. |
| V3.3 | Sıkılaştırılmış etiketler ve plaka bazında bölme; çok hücreli atama + `ltrb`, EMA, ölçülmüş açı dağılımı, AP@0.5:0.95 ile model seçimi. |

## Lisans

Kod MIT lisanslıdır (repo kökündeki `LICENSE`). Veri setleri ve ağırlıklar bu lisansın kapsamında değildir; veri setlerinin kendi
lisansları geçerlidir.
