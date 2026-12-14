# Aşama 2 yardımcıları: plakaya göre dengeli katlar, karışık sampler, çapraz doğrulama, BN kalibrasyonu.
import random
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler, Subset

import config
import dataset as ds
import train
from metrics import evaluate_predictions


# ---------------------------------------------------------------------------
# Katlar
# ---------------------------------------------------------------------------
def plate_folds(dset, k=5, seed=config.SEED, narrow_w=config.MIN_W):
    """Plakaya göre k kat: aynı plakanın bütün kırpıntıları aynı katta.
    Dar plakalar (H=32'de narrow_w'den dar kırpıntısı olan) önce sıralanıp katlara sırayla dağıtılır,
    böylece her katta dar oranı eşit olur. Dönüş: [(train_idx, val_idx), ...]"""
    groups = defaultdict(list)
    for i, text in enumerate(dset.texts):
        groups[text].append(i)
    plates = sorted(groups)
    random.Random(seed).shuffle(plates)

    def is_narrow(plate):
        return any(ds.scaled_width(*dset.shapes[i]) < narrow_w for i in groups[plate])

    order = [p for p in plates if is_narrow(p)] + [p for p in plates if not is_narrow(p)]
    fold_of = {p: j % k for j, p in enumerate(order)}
    folds = []
    for f in range(k):
        val_idx = sorted(i for p in plates if fold_of[p] == f for i in groups[p])
        train_idx = sorted(i for p in plates if fold_of[p] != f for i in groups[p])
        folds.append((train_idx, val_idx))
    return folds


def fold_report(dset, folds, narrow_w=config.MIN_W, rare_limit=60):
    """Her katın boyutu, dar oranı ve nadir harflerin katlara dağılımı."""
    total = Counter(c for t in dset.texts for c in t if c.isalpha())
    rare = sorted(c for c, n in total.items() if n <= rare_limit)
    print(f'{"kat":<4} {"dosya":>6} {"plaka":>6} {"dar %":>6}   nadir harfler (val sayısı): ' + ' '.join(rare))
    all_val = []
    for f, (train_idx, val_idx) in enumerate(folds):
        assert not set(dset.texts[i] for i in train_idx) & set(dset.texts[i] for i in val_idx), 'plaka sızıntısı'
        narrow = np.mean([ds.scaled_width(*dset.shapes[i]) < narrow_w for i in val_idx]) * 100
        counts = Counter(c for i in val_idx for c in dset.texts[i])
        plates = len(set(dset.texts[i] for i in val_idx))
        print(f'{f:<4} {len(val_idx):>6} {plates:>6} {narrow:>6.1f}   ' + ' '.join(f'{c}:{counts[c]}' for c in rare))
        all_val += val_idx
    assert sorted(all_val) == list(range(len(dset))), 'katlar seti tam kapsamıyor'
    print('Toplam harf sayısı (nadir): ' + ' '.join(f'{c}:{total[c]}' for c in rare))


# ---------------------------------------------------------------------------
# Karışık eğitim seti
# ---------------------------------------------------------------------------
class MixedEpochSampler(Sampler):
    """Her epoch: birincil setin tamamı + ikincil setten rastgele secondary_per_epoch örnek, birlikte karışık.
    ConcatDataset([birincil, ikincil]) ile kullanılır. Tohum seed + epoch: tekrarlanabilir, her epoch farklı."""

    def __init__(self, n_primary, n_secondary, secondary_per_epoch, seed=config.SEED):
        self.n_primary, self.n_secondary = n_primary, n_secondary
        self.secondary_per_epoch = min(secondary_per_epoch, n_secondary)
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n_primary + self.secondary_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        secondary = rng.choice(self.n_secondary, self.secondary_per_epoch, replace=False) + self.n_primary
        indices = np.concatenate([np.arange(self.n_primary), secondary])
        rng.shuffle(indices)
        self.epoch += 1
        return iter(indices.tolist())


def build_train_set(own_train, train_idx, autoria=None, ratio=1.0, seed=config.SEED):
    """Kendi set (alt küme) ve isteğe bağlı AUTO.RIA tekrarı. Dönüş: (dataset, sampler ya da None)."""
    own = Subset(own_train, train_idx)
    if autoria is None or ratio == 0:
        return own, None
    mixed = ConcatDataset([own, autoria])
    sampler = MixedEpochSampler(len(own), len(autoria), int(round(len(own) * ratio)), seed=seed)
    return mixed, sampler


# ---------------------------------------------------------------------------
# BatchNorm kalibrasyonu
# ---------------------------------------------------------------------------
@torch.no_grad()
def recalibrate_bn(model, dset, device, amp_dtype, batch_size=128):
    """Ağırlıklar sabit; BN çalışan ortalama/varyansı yalnızca dset üzerinden baştan hesaplanır."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                       # kümülatif ortalama
    loader = DataLoader(dset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=ds.collate_fn)
    model.train()
    for batch in loader:
        with torch.autocast(device_type=device, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            model(batch['images'].to(device))
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Çapraz doğrulama
# ---------------------------------------------------------------------------
def run_cv(name, own_train, own_eval, folds, autoria=None, ratio=0.0, extra_val=None, **fit_kwargs):
    """
    Her kat için: kendi setin diğer katları (+ isteğe bağlı AUTO.RIA) ile eğit, o katı her epoch ölç.
    Dönüş: katların dışındaki tahminler (kendi setin tamamı), kat sonu ek val sonuçları, epoch eğrileri.
    extra_val: {'mete': (dataset, mask_tr), 'eu': (...)} -> yalnızca her katın sonunda ölçülür.
    """
    device, amp_dtype, _ = train.precision_setup()
    texts, preds, files, idx_all = [], [], [], []
    extra = defaultdict(list)
    curves = []
    for f, (train_idx, val_idx) in enumerate(folds):
        print(f'\n===== {name} | kat {f + 1}/{len(folds)} | train {len(train_idx)} val {len(val_idx)} =====')
        train_set, sampler = build_train_set(own_train, train_idx, autoria, ratio, seed=config.SEED + f)
        val_set = Subset(own_eval, val_idx)
        history, model = train.fit(train_set, {'own': (val_set, True)}, run_name=f'stage2_cv/{name}_f{f}',
                                   sampler=sampler, save_weights=False, return_model=True, **fit_kwargs)
        curves.append([row['own_plate_acc'] for row in history])
        t, p, fn = train.predict(model, val_set, device, amp_dtype, mask_tr=True)
        texts += t
        preds += p
        files += fn
        idx_all += list(val_idx)
        for vname, (vset, mask_tr) in (extra_val or {}).items():
            m = train.evaluate(model, vset, device, amp_dtype, mask_tr)
            extra[vname].append(m['plate_acc'])
            print(f'  kat sonu {vname}: plaka {m["plate_acc"]:.4f} CER {m["cer"]:.4f}')
    oof = evaluate_predictions(texts, preds, files, top_k=10)
    return {'name': name, 'oof': oof, 'oof_texts': texts, 'oof_preds': preds, 'oof_idx': idx_all,
            'extra': dict(extra), 'curves': np.array(curves)}
