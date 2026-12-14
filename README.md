# Türk plakası tanıma (ALPR), sıfırdan

Bir fotoğraftaki Türk plakalarını bulup okuyan, iki modelden oluşan bir sistem. Önceden eğitilmiş ağırlık, hazır
mimari ya da tespit/OCR kütüphanesi kullanılmadı. İki model de saf PyTorch ile tasarlanıp sıfırdan eğitildi.

```
fotoğraf ──► Model 1: tespit ──► plaka kutuları ──► marjlı kırpma ──► Model 2: okuma ──► "34ABC123"
             (detection/)                                             (recognition/)
```

İki model ayrı veriyle, ayrı eğitildi ve yalnızca çıkarımda birleşir.

## Sonuçlar

Her iki modelin test seti de yalnızca bir kez, model ve eşikler seçildikten sonra ölçüldü.

| Model | Görev | Test | Sonuç |
|---|---|---|---|
| **Model 1** | Plaka tespiti | 250 görüntü / 256 plaka | AP@0.5 **0.994**, AP@0.5:0.95 0.773; 0.50 eşiğinde recall 0.977, precision 0.980 |
| **Model 2** | Plaka okuma | Hacettepe TR-250, 244 plaka | Plaka doğruluğu **%86,9**, CER %3,12 |

| | Model 1 | Model 2 |
|---|---|---|
| Mimari | CNN + genişletilmiş residual bloklar, 120×120 ızgara (stride 8), skor + `ltrb` kutu | Residual CNN + 2 katmanlı BiLSTM + CTC |
| Girdi | 960×960 letterbox, renkli | 32×160, gri |
| Parametre | 1.326.293 | 2.157.445 |
| İşlem | 24,8 GMAC | 0,395 GMAC |
| Kayıp | Quality Focal Loss + 5 × CIoU | CTC |
| Çıkış işleme | Eşik 0,50 + NMS 0,5 | Beam search (10) + Türk plaka formatı kısıtı |

**Uçtan uca ölçüm yok.** Hacettepe TR-250'nin sahne fotoğrafları Model 1'in eğitim, doğrulama ve test setlerine
dağıtıldı. Bu yüzden iki modelin birlikte doğruluğu bu sette ölçülmedi; tek fotoğraf demosu yalnızca gösterim
içindir. Temiz bir uçtan uca ölçüm için iki modelin de görmediği sahne fotoğrafları gerekir.

Ayrıntılı sonuçlar, hata analizleri ve bilinen zayıflıklar her modelin kendi README'sindedir:
[`detection/README.md`](detection/README.md), [`recognition/README.md`](recognition/README.md).

## Repo yapısı

```
turkish-alpr/
├── detection/         Model 1: plaka tespiti
│   ├── src/           model, kayıp, artırma, eğitim, değerlendirme, çıkarım (infer.py)
│   ├── data_prep/     veri denetimi, letterbox ve bölme kontrolleri
│   ├── eda/
│   └── notebooks/     01_train, 02_evaluate, 03_inference (Colab)
├── recognition/       Model 2: plaka okuma
│   ├── src/           model, CTC kaybı, çözümleme, eğitim, ince ayar
│   ├── data_prep/     validation, test, AUTO.RIA ve kendi set hazırlığı
│   ├── eda/
│   └── notebooks/     01_stage1_pretrain, 02_stage2_finetune, 03_evaluate, 04_demo_single_photo (Colab)
├── requirements.txt   iki projenin gereksinimleri
├── ruff.toml          ortak kod denetimi ayarları
└── LICENSE
```

İki projede aynı adlı modüller var (`config.py`, `dataset.py`, `model.py` ...). Bu yüzden ikisi aynı Python
sürecinde import edilmez. Tek fotoğraf akışında Model 1 arka planda ayrı bir süreçte çalışır
(`recognition/notebooks/04_demo_single_photo.ipynb`).

## Kurulum

```bash
pip install -r requirements.txt
```

Eğitim ve notebook'lar Google Colab (GPU) için yazıldı. Yollar her projenin `src/config.py` dosyasındadır ve ortam
değişkenleriyle değiştirilebilir: Model 1 için `ALPR_*`, Model 2 için `OCR_*`.

**Ağırlıklar** repoda değil, GitHub Releases'ta (`v1.0`):

| Release dosyası | Kaynağı | Konacağı yer | Boyut |
|---|---|---|---|
| `detection_v33_C_best.pt` | Model 1, `runs/v33_C/best.pt` (en iyi epoch 23) | `detection/weights/v33_C/best.pt` | ~20 MB |
| `recognition_stage2_final.pt` | Model 2, `runs/stage2_final/last.pt` (son epoch) | `recognition/weights/stage2_final.pt` | ~8 MB |

```bash
REL=https://github.com/<kullanici-adi>/turkish-alpr/releases/download/v1.0
mkdir -p detection/weights/v33_C recognition/weights
curl -L -o detection/weights/v33_C/best.pt   $REL/detection_v33_C_best.pt
curl -L -o recognition/weights/stage2_final.pt $REL/recognition_stage2_final.pt
sha256sum -c SHA256SUMS
```

Her modelin tek başına çıkarım örneği kendi README'sindedir.

## İki modelin birlikte kullanımı

- **Model 1:** `infer.Dedektor(ckpt, score_thresh=0.50).tahmin(foto)` her plaka için `skor` ve `kutu_px` döndürür. `kutu_px = [x0, y0, x1, y1]`, orijinal fotoğraf pikselinde.
- **Kırpma:** Kutu, Model 2'nin eğitildiği marjla genişletilip kırpılır: kenar başına yatayda genişliğin %10'u, dikeyde yüksekliğin %20'si (`recognition/src/config.py`: `MARGIN_X`, `MARGIN_Y`). `detection/src/infer.py`'deki `kirp`'in varsayılan payı iki eksende %10 olduğu için Model 2'ye bu fonksiyonla kırpım verilmez.
- **Model 2:** Kırpılan plakayı okur; metni ve güveni (beam'in en iyi dizisinin olasılığı) döndürür.

Akışın tamamı ve görselleştirmesi: `recognition/notebooks/04_demo_single_photo.ipynb`.

## Veri setleri

Görüntüler bu repoda yok; her kaynağın kendi lisansı geçerlidir.

| Set | Kullanıldığı yer |
|---|---|
| [`smaildurcan/turkish-license-plate-dataset`](https://www.kaggle.com/datasets/smaildurcan/turkish-license-plate-dataset) | Model 1 |
| Türk plakalı ek fotoğraflar (platesmania.com) | Model 1 |
| [Turkish License Plate 250](https://zenodo.org/records/23369685) (Hacettepe Üniversitesi) | Model 1 (sahne fotoğrafları), Model 2 (test) |
| [AUTO.RIA Numberplate OCR EU](https://github.com/ria-com/nomeroff-net) (CC BY 4.0) | Model 2 ön eğitim |
| [Roboflow `metehan-yasar/part2-zirye`](https://universe.roboflow.com/metehan-yasar/part2-zirye/dataset/1) (CC BY 4.0) | Model 2 doğrulama |
| Kendi çekilmiş fotoğraflar (paylaşılmıyor) | Model 2 ince ayar |

## Kod denetimi

```bash
ruff check .
```

## Lisans

Kod MIT lisanslıdır ([`LICENSE`](LICENSE)). Veri setleri ve ağırlıklar bu lisansın kapsamında değildir.
