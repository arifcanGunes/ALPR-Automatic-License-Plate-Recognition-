# OCR Dataset: listeleme fonksiyonları, PlateDataset, resize_and_pad, collate_fn, worker_init_fn.
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import config

# OpenCV kendi iş parçacıklarını açmasın (DataLoader worker'larıyla çakışıyor)
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp'}


# ---------------------------------------------------------------------------
# Listeleme: her set için (resim yolu, etiket) listesi
# ---------------------------------------------------------------------------
def load_pairs(set_dir):
    """set_dir/images + set_dir/labels altındaki eşleşen dosyaları okur."""
    set_dir = Path(set_dir)
    image_dir, label_dir = set_dir / 'images', set_dir / 'labels'
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    pairs, missing = [], []
    for image_path in images:
        label_path = label_dir / f'{image_path.stem}.txt'
        if not label_path.exists():
            missing.append(image_path.name)
            continue
        pairs.append((image_path, label_path.read_text(encoding='utf-8').strip()))
    if missing:
        raise FileNotFoundError(f'{set_dir}: {len(missing)} resmin etiketi yok, örnek: {missing[:5]}')
    return pairs


def load_autoria_train():
    return load_pairs(config.AUTORIA_TRAIN_DIR)


def load_autoria_val():
    return load_pairs(config.AUTORIA_VAL_DIR)


def load_mete_val():
    return load_pairs(config.METE_VAL_DIR)


def load_test():
    return load_pairs(config.TEST_DIR)


def load_own():
    return load_pairs(config.OWN_DIR)


# ---------------------------------------------------------------------------
# Etiket <-> id
# ---------------------------------------------------------------------------
def encode_text(text):
    return [config.CHAR_TO_ID[c] for c in text]


def decode_ids(ids):
    return ''.join(config.ID_TO_CHAR[i] for i in ids if i != config.BLANK_ID)


# ---------------------------------------------------------------------------
# Geometri
# ---------------------------------------------------------------------------
def scaled_width(h, w, target_h=config.IMG_H):
    """Yükseklik target_h'ye getirildiğinde oranı koruyan genişlik."""
    return max(1, int(round(w * target_h / h)))


def resize_image(img, new_h, new_w):
    """Küçültürken INTER_AREA, büyütürken INTER_LINEAR."""
    h, w = img.shape
    if (new_h, new_w) == (h, w):
        return img
    shrinking = new_h * new_w < h * w
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, new_h), interpolation=interpolation)


def resize_and_pad(img, pad_value=config.PAD_VALUE, left_offset=0):
    """uint8 (h, w) -> uint8 (IMG_H, IMG_W). Sola yaslanır, sağ dolgu.
    H=32'de genişlik MIN_W ile IMG_W arasındaysa oran korunur; MIN_W'den dar olan MIN_W'ye gerilir
    (açılı çekilmiş dar plakalar), IMG_W'den geniş olan IMG_W'ye sıkıştırılır."""
    h, w = img.shape
    new_w = min(max(scaled_width(h, w), config.MIN_W), config.IMG_W)
    resized = resize_image(img, config.IMG_H, new_w)
    left_offset = max(0, min(left_offset, config.IMG_W - new_w))
    canvas = np.full((config.IMG_H, config.IMG_W), pad_value, dtype=np.uint8)
    canvas[:, left_offset:left_offset + new_w] = resized
    return canvas


def read_gray(path, max_h=None):
    """PIL ile okuyup gri yapar; max_h'den yüksekse oranı koruyarak küçültür."""
    with Image.open(path) as im:
        img = np.asarray(im.convert('L'), dtype=np.uint8)
    if max_h is not None and img.shape[0] > max_h:
        h, w = img.shape
        img = resize_image(img, max_h, scaled_width(h, w, max_h))
    return img


def stored_shape(path, max_h=None):
    """Resmi çözmeden RAM'de tutulacak boyutu hesaplar (ilk geçiş)."""
    with Image.open(path) as im:
        w, h = im.size
    if max_h is not None and h > max_h:
        return max_h, scaled_width(h, w, max_h)
    return h, w


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class PlateDataset(Dataset):
    """Bütün resimler RAM'de tek bir salt-okunur uint8 tamponda durur.

    samples:    [(path, label), ...]
    max_h:      RAM'de tutulacak en büyük yükseklik (TR setleri 96, AUTO.RIA None -> 64 olduğu gibi)
    train:      True ise rastgele dolgu grisi ve rastgele sol boşluk
    augment_fn: uint8 (h, w) alıp uint8 (h, w) döndüren fonksiyon (sadece train'de verilir)
    """

    def __init__(self, samples, name, max_h=None, train=False, augment_fn=None, verbose=True):
        self.name = name
        self.train = train
        self.augment_fn = augment_fn

        self.filenames = [Path(p).name for p, _ in samples]
        self.texts = [t for _, t in samples]
        self._check_labels()
        self.targets = [encode_text(t) for t in self.texts]

        # 1. geçiş: boyutlar
        n = len(samples)
        self.shapes = np.zeros((n, 2), dtype=np.int32)
        for i, (path, _) in enumerate(samples):
            self.shapes[i] = stored_shape(path, max_h)
        sizes = self.shapes[:, 0].astype(np.int64) * self.shapes[:, 1]
        self.offsets = np.zeros(n, dtype=np.int64)
        self.offsets[1:] = np.cumsum(sizes)[:-1]

        # 2. geçiş: tamponu doldur
        self.buffer = np.empty(int(sizes.sum()), dtype=np.uint8)
        for i, (path, _) in enumerate(samples):
            img = read_gray(path, max_h)
            if img.shape != tuple(self.shapes[i]):
                raise RuntimeError(f'{path}: boyut uyuşmuyor {img.shape} != {tuple(self.shapes[i])}')
            self.buffer[self.offsets[i]:self.offsets[i] + sizes[i]] = img.ravel()
            if verbose and (i + 1) % 10000 == 0:
                print(f'  {name}: {i + 1}/{n} yüklendi')
        self.buffer.setflags(write=False)
        self.offsets.setflags(write=False)
        self.shapes.setflags(write=False)

        if verbose:
            self.report()

    def _check_labels(self):
        empty, bad_chars, too_long = [], [], []
        for fname, text in zip(self.filenames, self.texts):
            if not text:
                empty.append(fname)
            elif any(c not in config.CHAR_TO_ID for c in text):
                bad_chars.append(f'{fname}:{text}')
            elif len(text) > config.MAX_LABEL_LEN:
                too_long.append(f'{fname}:{text}')
        problems = []
        if empty:
            problems.append(f'boş etiket {len(empty)} (örnek {empty[:5]})')
        if bad_chars:
            problems.append(f'karakter seti dışı {len(bad_chars)} (örnek {bad_chars[:5]})')
        if too_long:
            problems.append(f'CTC sınırını aşan (>{config.MAX_LABEL_LEN}) {len(too_long)} (örnek {too_long[:5]})')
        if problems:
            raise ValueError(f'{self.name} etiket hataları: ' + '; '.join(problems))

    def report(self):
        h = self.shapes[:, 0]
        w32 = np.array([scaled_width(hh, ww) for hh, ww in self.shapes])
        lengths = np.array([len(t) for t in self.texts])
        over_160 = int((w32 > config.IMG_W).sum())
        under_min = int((w32 < config.MIN_W).sum())
        over_warn = np.where(w32 > config.WIDTH_WARN)[0]
        print(f'[{self.name}] {len(self)} örnek | RAM {self.buffer.nbytes / 1e6:.1f} MB')
        print(f'  saklanan yükseklik: min {h.min()}  medyan {int(np.median(h))}  max {h.max()}')
        print(f'  H=32 genişlik: min {w32.min()}  medyan {int(np.median(w32))}  max {w32.max()}  '
              f'| >{config.IMG_W}: {over_160} (sıkıştırılacak) | <{config.MIN_W}: {under_min} (gerilecek)')
        if len(over_warn):
            examples = [f'{self.filenames[i]}({w32[i]})' for i in over_warn[:5]]
            print(f'  UYARI >{config.WIDTH_WARN} px: {len(over_warn)} örnek {examples}')
        values, counts = np.unique(lengths, return_counts=True)
        print('  etiket uzunlukları: ' + ', '.join(f'{v}:{c}' for v, c in zip(values, counts)))

    def __len__(self):
        return len(self.texts)

    def get_raw(self, idx):
        h, w = self.shapes[idx]
        start = self.offsets[idx]
        return self.buffer[start:start + h * w].reshape(h, w)

    def __getitem__(self, idx):
        img = self.get_raw(idx)
        if self.augment_fn is not None:
            img = self.augment_fn(img.copy())   # tampon salt-okunur, kopya üzerinde çalış
        if self.train:
            pad_value = random.randint(*config.TRAIN_PAD_RANGE)
            left_offset = random.randint(0, config.TRAIN_MAX_LEFT_SHIFT)
        else:
            pad_value, left_offset = config.PAD_VALUE, 0
        img = resize_and_pad(img, pad_value, left_offset)
        image = torch.from_numpy(img).float().div_(127.5).sub_(1.0).unsqueeze(0)  # 1x32x160, [-1, 1]
        return {
            'image': image,
            'target': torch.tensor(self.targets[idx], dtype=torch.long),
            'text': self.texts[idx],
            'filename': self.filenames[idx],
        }


# ---------------------------------------------------------------------------
# DataLoader yardımcıları
# ---------------------------------------------------------------------------
def collate_fn(batch):
    return {
        'images': torch.stack([b['image'] for b in batch]),                 # (B, 1, 32, 160) float32
        'targets': torch.cat([b['target'] for b in batch]),                 # (sum L,) long
        'target_lengths': torch.tensor([len(b['target']) for b in batch], dtype=torch.long),  # CPU'da kalır
        'texts': [b['text'] for b in batch],
        'filenames': [b['filename'] for b in batch],
    }


def worker_init_fn(worker_id):
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
