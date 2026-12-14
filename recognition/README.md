# Model 2: Türk plakası okuma (CRNN + CTC)

Kırpılmış bir plaka görüntüsünü metne çeviren model. Model 1'in (plaka tespiti) bulduğu kutu kırpılır ve bu model
okur:

```
sahne fotoğrafı → Model 1 (tespit) → kutu → %10 / %20 marjla kırp → Model 2 (okuma) → "34ABC123"
```

Model önceden eğitilmiş ağırlık kullanılmadan sıfırdan tasarlanıp eğitildi. Bütün tasarım kararları ölçümlere
dayanıyor. Test seti yalnızca bir kez, önceden belirlenmiş yöntemle ölçüldü.

## Sonuçlar

**Hacettepe TR-250 test seti** (244 plaka, bağımsız kaynak, eğitimde ve seçimde hiç kullanılmadı):

| Model | Çözümleme | Plaka doğruluğu | CER |
|---|---|---|---|
| Aşama 1 (yalnız AUTO.RIA) | greedy | %79,9 | |
| Aşama 1 (yalnız AUTO.RIA) | beam + TR format | %83,6 | |
| Aşama 2 (+ kendi set) | greedy | %86,1 | |
| **Aşama 2 (+ kendi set)** | **beam + TR format** | **%86,9** | **%3,12** |

Ana sonuç son satırdır. Model ve çözümleme yöntemi test ölçülmeden önce seçildi; diğer satırlar yalnızca bağlam
içindir. 244 örnekte belirsizlik payı yaklaşık ±2 puandır.

**Türk validation seti** (Roboflow part2, 648 kırpıntı / 310 plaka): %97,8 (greedy), %98,1 (beam + TR format).
Bu set model ve ayar seçiminde kullanıldığı için sonucu iyimserdir; asıl ölçüt test setidir.

### Gelişim

| Adım | Mete val | Ne değişti |
|---|---|---|
| İlk ön eğitim (`stage1_h128`) | %79,0 | AUTO.RIA ile 80 epoch |
| Çıkarımda dar kırpıntıyı germe | %90,4 | Yeniden eğitim yok; 32 px'te 80 px'ten dar plaka 80'e gerilir |
| Deney B (`stage1_minw80_geo`) | %96,0 | Germe eğitimde de + güçlü geometri (±10° döndürme, ±15° kayma, %8 perspektif) |
| Aşama 2 (`stage2_final`) | %97,8 | Kendi setle ince ayar |

### Bilinen zayıflıklar

- **Açılı yakın çekimler.** Testte kaynak yüksekliği 60–96 px olan kırpıntılarda doğruluk %75,5; 32 hatanın üçte
  biri bu grupta. Bunlar yakından ve açıyla çekilmiş plakalar (güçlü perspektif, gölge, parlama). Küçük kırpıntılar
  ise beklenenden iyi okunuyor (25 px ve altı: %91).
- **Baştaki il kodunun kaybolması.** Kalan hataların büyük kısmında baştaki iki rakam eksik okunuyor. Format kısıtı
  burada iki haneli bir il kodu olması gerektiğini bilir, ama eksik rakamın ne olduğunu bilemez.
- **Güven eşiği.** `read_plate` bir güven değeri döndürüyor. Bu değer için henüz bir eşik kalibre edilmedi.
- **Uçtan uca ölçüm yok.** Hacettepe'nin sahne fotoğrafları (`test_full`) Model 1'in eğitiminde kullanıldı. Bu
  yüzden iki modelin birlikte doğruluğu bu sette ölçülmedi; `04_demo_single_photo` yalnızca gösterim içindir.

## Model

| | |
|---|---|
| Girdi | 1×32×160, gri, [-1, 1]. Oran korunur, sola yaslanır, sağ taraf gri dolgu. 32 px'te 80 px'ten dar olan 80'e gerilir, 160'tan geniş olan 160'a sıkıştırılır. |
| CNN | Residual bloklar, 32 → 64 → 128 → 256 kanal; yükseklik 32 → 1, genişlik 160 → 40 |
| Dizi | 2 katmanlı BiLSTM (gizli boyut 128) + Linear |
| Çıkış | 40 zaman adımı × 37 sınıf (0-9, A-Z, blank) |
| Kayıp | CTC. Sonsuz kayıp veren örnekler loglanır ve kayıp yalnızca geçerli örneklerle yeniden hesaplanır. |
| Boyut | 2.157.445 parametre, görüntü başına 0,395 GMAC, ağırlık dosyası ~8,3 MB |
| Çözümleme | Beam search (genişlik 10) + Türk plaka formatı kısıtı; Türk setlerinde Q, W, X yasak |

Türk plaka formatı: il kodu 01–81 + (1 harf ve 4–5 rakam | 2 harf ve 3–4 rakam | 3 harf ve 2–3 rakam).

## Eğitim

**Aşama 1: ön eğitim.** AUTO.RIA'nın 67.095 Avrupa plakasıyla.
- AdamW, lr 1e-3, weight decay 1e-4.
- 1 epoch ısınma, ardından cosine ile 1e-5'e iniş.
- Batch 128, 80 epoch.
- `autoria` augmentation profili.
- A100'de (bf16) yaklaşık 20 dakika.

**Aşama 2: ince ayar.** Kendi setin 872 kırpıntısıyla.
- lr 3e-4, ardından 1e-6'ya iniş; weight decay 1e-3.
- 5 epoch ısınma, batch 64, 60 epoch, çıkış dropout 0,3.
- `tr` augmentation profili.
- Ayarlar plakaya göre 5 katlı çapraz doğrulamayla seçildi: kendi setin tek başına kullanılması (S2-a, %94,9), AUTO.RIA ile karıştırılmasından (S2-b, %94,4) daha basit ve en az onun kadar iyi.
- Kullanılan model son epoch'unki (`last.pt`). Validation'a göre en iyi epoch'u seçmek, validation'ı bir kez daha seçim için kullanmak olurdu.

**Augmentation** (`src/augment.py`) iki profil olarak tanımlı:
- **`autoria`:** AUTO.RIA kırpıntıları sıfır marjlı ve düz (en/boy oranı hep ~4,6). Bu profil onları Türk kırpıntılarına benzetir: marj ekleme/kırpma, oranı 1,2–4,0'a sıkıştırma, ±10° döndürme, ±15° kayma, %8 perspektif.
- **`tr`:** Hafif geometri uygular: ±3°, ±5°, %3.

İki profilde ortak olanlar: küçültüp büyütme, bulanıklık (germe oranına göre ayarlanır), parlaklık, kontrast, gama, gürültü ve JPEG sıkıştırması.

## Veri setleri

| Set | Rol | Boyut | Kaynak ve lisans |
|---|---|---|---|
| AUTO.RIA Numberplate OCR EU (2023-06-26) | Ön eğitim + EU val | 67.095 + 3.653 | [Nomeroff Net](https://github.com/ria-com/nomeroff-net), CC BY 4.0 |
| Roboflow `metehan-yasar/part2-zirye` v1 | Türk validation ("Mete val") | 648 kırpıntı / 310 plaka | [Roboflow Universe](https://universe.roboflow.com/metehan-yasar/part2-zirye/dataset/1), CC BY 4.0 |
| Turkish License Plate 250 (Hacettepe Üniversitesi) | Test | 244 plaka | [Zenodo](https://zenodo.org/records/23369685); kullanım koşulları set sayfasında |
| Kendi set | İnce ayar | 872 kırpıntı | Paylaşılmıyor (gerçek araç fotoğrafları) |

Veriler bu repoda yok. `data_prep/` altındaki notebook'lar ham setleri indirilmiş halinden işler:
- **Validation:** Roboflow'un karakter kutularından plaka metni çıkarıldı. Çift kutulu, iki satırlı ve formata uymayan 160 dosya otomatik ayıklandı. Kalan 653 kırpıntının hepsi gözle kontrol edildi: 14 etiket düzeltildi, 5 dosya çıkarıldı.
- **Test:** 250 fotoğrafın hepsi gözle kontrol edildi: 8 etiket düzeltildi, 6 fotoğraf çıkarıldı. Kırpıntılar çıkarımla aynı marjla kesildi.
- **AUTO.RIA:** 6–9 karakterli tek satırlı plakalar tutuldu. Türk val/test setleriyle ve kendi EU val bölümüyle sızıntı temizlendi. Görüntüler gri ve 64 px yüksekliğe küçültüldü (11 GB → ~700 MB).
- **Kendi set:** Model 1'in kutularıyla kırpıldı. 4 yabancı plaka çıkarıldı, 2 etiket düzeltildi.

## Klasör yapısı

```
recognition/
├── src/                     model ve eğitim kodu
│   ├── config.py            bütün sabitler ve yollar
│   ├── dataset.py           PlateDataset (RAM'de tek tampon), resize_and_pad
│   ├── augment.py           autoria ve tr profilleri
│   ├── model.py             CRNN
│   ├── loss.py              güvenli CTC kaybı
│   ├── decode.py            greedy, beam search, TR format kısıtı
│   ├── metrics.py           plaka doğruluğu, CER, karışan karakterler
│   ├── train.py             eğitim döngüsü, checkpoint, devam
│   └── finetune.py          plakaya göre katlar, karışık sampler, çapraz doğrulama
├── data_prep/               ham setlerden data/processed ve Colab zip'leri
│   ├── prepare_val.ipynb
│   ├── prepare_test.ipynb
│   ├── prepare_autoria.ipynb
│   └── prepare_own.ipynb
├── eda/
│   └── eda.ipynb            dört setin analizi ve karşılaştırması
└── notebooks/               Colab (GPU)
    ├── 01_stage1_pretrain.ipynb
    ├── 02_stage2_finetune.ipynb
    ├── 03_evaluate.ipynb
    └── 04_demo_single_photo.ipynb
```

## Çalıştırma

**1. Veri hazırlığı (yerel).** Ham setler `data/raw/` altına konur:
- `roboflow_part2/`
- `tr250/`
- `own/plate_crops/`

`data_prep` notebook'ları şu sırayla çalıştırılır: `prepare_val` → `prepare_test` → `prepare_own`. `prepare_autoria` 11 GB indirdiği için Colab'de çalıştırıldı. Çıktılar `data/processed/` altına yazılır; Drive'a yüklenecek zip'ler de burada üretilir. İstenirse ardından `eda/eda.ipynb` çalıştırılır.

**2. Eğitim ve değerlendirme (Colab).** Drive'da `ocr_project/` klasörü kurulur:
- `src/` (bu repodaki `src`)
- `runs/`
- her veri seti için bir klasör, içinde `data/<zip>`

Klasör adları notebook'ların kurulum hücresindeki `FOLDERS` sözlüğündedir. Notebook'lar şu sırayla çalıştırılır: `01` → `02` → `03`. Colab dışında çalıştırmak için `config` import edilmeden önce `OCR_PROJECT_ROOT`, `OCR_DATA_DIR` ve `OCR_LOCAL_RUNS_DIR` ortam değişkenleri ayarlanır.

Eğitimler kopmaya karşı korunur:
- Her epoch'ta yerel diske `last.pt` ve `resume.pt` yazılır, Drive'a atomik olarak kopyalanır.
- `train.fit(..., resume=True)` kaldığı yerden devam eder.

**Tekrarlanabilirlik notu:** Aşama 1 koşuları, bulanıklığın germe oranına göre ayarlanmasından önce yapıldı. `stage1_h128` ayrıca `MIN_W` germesinden de önce yapıldı. `01` notebook'u bu koşuları o zamanki ayarlarla kurar. Bugünkü kodla tekrar koşulduklarında sonuçlar küçük farklarla değişebilir.

## Çıkarım

Son model (`stage2_final/last.pt`, ~8,3 MB) GitHub Releases'tan indirilip bu klasörde `weights/stage2_final.pt`
olarak konur. Girdi, Model 1'in kutusundan `config.MARGIN_X` / `config.MARGIN_Y` marjıyla kırpılmış plakadır.
Örnek `recognition/` klasöründen çalıştırılır:

```python
import sys
sys.path.insert(0, "src")

import math

import numpy as np
import torch
from PIL import Image

import config
import dataset as ds
import train
from decode import beam_decode_one

model, _ = train.load_weights("weights/stage2_final.pt", device="cpu")
model.eval()


def read_plate(crop_path):
    """Marjlı plaka kırpıntısı -> (metin, güven)."""
    gray = np.asarray(Image.open(crop_path).convert("L"), dtype=np.uint8)
    h, w = gray.shape
    if h > config.TR_MAX_H:
        gray = ds.resize_image(gray, config.TR_MAX_H, ds.scaled_width(h, w, config.TR_MAX_H))
    x = torch.from_numpy(ds.resize_and_pad(gray)).float().div(127.5).sub(1.0)[None, None]   # 1x1x32x160
    with torch.no_grad():
        log_probs = model(x).log_softmax(2)[:, 0].numpy()                                   # (T=40, 37)
    text, score = beam_decode_one(log_probs, beam_width=10, constrain_tr=True, mask_tr=True)
    return text, math.exp(score)


print(read_plate("plate.png"))
```

Fotoğraftan başlayan iki modelli akış için: `notebooks/04_demo_single_photo.ipynb`.

## Gereksinimler

Python 3.10+; `pip install -r requirements.txt`. Eğitim Colab'de (Python 3.13, A100 / T4) yapıldı.
Hassasiyet donanıma göre otomatik seçilir: Ampere ve sonrası GPU'larda bf16, eski GPU'larda fp16 + GradScaler.

## Lisans

Kod MIT lisanslıdır (repo kökündeki `LICENSE`). Veri setleri ve ağırlıklar bu lisansın kapsamında değildir; veri
setlerinin kendi lisansları geçerlidir.
