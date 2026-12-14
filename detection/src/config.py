"""
config.py - Model 1 (plaka tespiti) yollari ve dagitim sabitleri.

Varsayilanlar Colab + Drive duzenine gore. Her yol bir ortam degiskeniyle
degistirilebilir, ornegin yerelde:

    export ALPR_ROOT=~/alpr-project
    export ALPR_DATA=~/alpr-project/data/splits_small

Model mimarisine ait sabitler (tuval 960, stride 8, dolgu 114 ...) burada
degil, ait olduklari modullerde durur (letterbox.py, model.py): onlar
degisirse egitilmis checkpoint gecersiz olur, ortama gore ayarlanacak
seyler degildir.

Not: Model 2'nin (recognition) da bir config.py'si var. Iki model ayni
Python surecinde import edilmez (dataset.py, model.py gibi ayni adli
moduller cakisir); demo Model 1'i ayri bir surecte calistirir.
"""

from __future__ import annotations

import os
from pathlib import Path


def _path(env: str, default) -> Path:
    return Path(os.environ.get(env, str(default))).expanduser()


# ------------------------------------------------------------------- yollar

PROJECT_ROOT = _path("ALPR_ROOT", "/content/drive/MyDrive/alpr-project")
SRC_DIR = Path(__file__).resolve().parent

# egitim verisi: {train,val,test}/{images,labels}, YOLO etiketleri
DATA_DIR = _path("ALPR_DATA", "/content/splits_small")
DATA_ZIP = _path("ALPR_DATA_ZIP", PROJECT_ROOT / "dataset.zip")
SPLIT_MANIFEST = _path("ALPR_MANIFEST", "/content/split_manifest.csv")

# letterbox onbellegi YEREL diskte olmali (Drive/FUSE uzerinde memmap yavas)
CACHE_DIR = _path("ALPR_CACHE", "/content/lb_cache")

RUNS_DIR = _path("ALPR_RUNS", PROJECT_ROOT / "runs")
CHECKPOINT = _path("ALPR_CKPT", RUNS_DIR / "v33_C" / "best.pt")

# ------------------------------------------------------- dagitim sabitleri

# Skor esigi CHECKPOINT'e aittir; baska bir kosunun esigi tasinamaz.
# 0.15 V3 (runs/v3_ana) icin secilmisti; v33_C icin val'de secilen esik 0.50
# ve Dedektor(score_thresh=0.50) ile acikca verilmeli. Deger, davranis
# degismesin diye burada eski haliyle duruyor.
SCORE_THRESH = 0.15
NMS_THRESH = 0.5
TOPK = 300            # NMS'e girecek aday ust siniri

# OCR kirpim payi: kutu boyutunun orani olarak, her kenara (infer.kirp ve
# yedek.kirp varsayilani). Not: Model 2 yatayda 0.10, dikeyde 0.20 payla
# egitildi; bu deger su an iki eksende de 0.10.
CROP_PAD = 0.10
