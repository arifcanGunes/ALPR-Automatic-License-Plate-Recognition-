# OCR (Model 2) sabitleri. Kararların gerekçesi "Mimari Karar Kaydı" belgesinde.
import os
from pathlib import Path

# ---------- Yollar ----------
# Varsayılanlar Colab düzeni. Başka bir ortamda config'i import etmeden önce ortam değişkenleriyle
# değiştirilebilir, ör. os.environ['OCR_PROJECT_ROOT'] = '/home/kullanici/ocr_project'
PROJECT_ROOT = Path(os.environ.get('OCR_PROJECT_ROOT', '/content/drive/MyDrive/ocr_project'))
RUNS_DIR = PROJECT_ROOT / 'runs'
LOGS_DIR = PROJECT_ROOT / 'logs'
STATS_DIR = PROJECT_ROOT / 'stats'
# Eğitim sırasında checkpoint'ler önce buraya (hızlı yerel disk) yazılır, sonra RUNS_DIR'e kopyalanır
LOCAL_RUNS_DIR = Path(os.environ.get('OCR_LOCAL_RUNS_DIR', '/content/runs_local'))

DATA_DIR = Path(os.environ.get('OCR_DATA_DIR', '/content/data'))  # zip'ler buraya açılıyor (geçici, hızlı)
AUTORIA_TRAIN_DIR = DATA_DIR / 'autoria' / 'train'
AUTORIA_VAL_DIR = DATA_DIR / 'autoria' / 'val'
AUTORIA_MANIFEST = DATA_DIR / 'autoria' / 'manifest.csv'
METE_VAL_DIR = DATA_DIR / 'val' / 'val'
TEST_DIR = DATA_DIR / 'test' / 'processed' / 'test'
TEST_FULL_DIR = DATA_DIR / 'test' / 'processed' / 'test_full'
OWN_DIR = DATA_DIR / 'own' / 'plate_crops'

# ---------- Karakter seti ----------
BLANK_ID = 0
CHARS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}   # 1..36
ID_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1                            # 37 (blank dahil)
TR_EXCLUDED_CHARS = 'QWX'   # sadece TR setlerinde çözümlemede maskelenir

# ---------- Girdi geometrisi ----------
IMG_H = 32
IMG_W = 160
MIN_W = 80                   # H=32'de bundan dar olan bu genişliğe gerilir (oran < 2.5)
SEQ_LEN = 40                 # CNN çıkışındaki zaman adımı (T)
MAX_LABEL_LEN = (SEQ_LEN - 1) // 2   # 2L+1 <= T  ->  L <= 19
WIDTH_WARN = 200             # H=32'ye ölçeklenince bundan genişse uyarı
TR_MAX_H = 96                # TR setleri RAM'de en fazla bu yükseklikte tutulur

PAD_VALUE = 128              # çıkarımda sağ dolgu
TRAIN_PAD_RANGE = (100, 155) # eğitimde rastgele dolgu grisi
TRAIN_MAX_LEFT_SHIFT = 12    # eğitimde rastgele sola boşluk (px)

# ---------- Kırpma marjları (test, kendi set, çıkarım) ----------
MARGIN_X = 0.10
MARGIN_Y = 0.20

# ---------- TR plaka formatı ----------
TR_PLATE_REGEX = r'^(0[1-9]|[1-7][0-9]|8[01])([A-Z]\d{4,5}|[A-Z]{2}\d{3,4}|[A-Z]{3}\d{2,3})$'

# ---------- Model ----------
CNN_CHANNELS = (32, 64, 128, 256)
LSTM_HIDDEN = 128
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.2
SEQ_DROPOUT = 0.1

SEED = 42
