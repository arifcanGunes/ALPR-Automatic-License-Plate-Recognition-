# Eğitim döngüsü: bf16 (A100) ya da fp16 + GradScaler (T4) tek kod yolunda, warmup + cosine LR,
# her epoch birden çok validation, ağırlık checkpoint'leri + tam devam durumu, atomik Drive senkronu.
import csv
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
import dataset as ds
from decode import greedy_decode
from loss import ctc_loss
from metrics import evaluate_predictions, format_confusions
from model import CRNN


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def precision_setup():
    """Donanımda bf16 olan GPU (Ampere+, ör. A100): bf16, scaler kapalı.
    Daha eski GPU (ör. T4): fp16 + scaler. CPU: kapalı.
    Not: torch.cuda.is_bf16_supported() öykünmeyi de sayıp T4'te True dönebiliyor, kullanmıyoruz."""
    if not torch.cuda.is_available():
        return 'cpu', None, False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    major, _ = torch.cuda.get_device_capability()
    if major >= 8:
        return 'cuda', torch.bfloat16, False
    return 'cuda', torch.float16, True


def build_optimizer(model, lr, weight_decay):
    """ndim < 2 olanlara (BN, bütün bias'lar, LSTM bias'ları) weight decay yok."""
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    return torch.optim.AdamW([{'params': decay, 'weight_decay': weight_decay},
                              {'params': no_decay, 'weight_decay': 0.0}], lr=lr)


def build_scheduler(optimizer, warmup_steps, total_steps, lr, min_lr):
    """Lineer ısınma, sonra cosine ile min_lr'ye iniş. Adım başına çağrılır."""
    floor = min_lr / lr

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def atomic_copy(src, dst):
    """Önce dst.tmp'ye kopyala, sonra yerine koy: kopma olursa yarım dosya kalmaz."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_log(history, path):
    """log.csv her seferinde geçmişten baştan yazılır (devamda çift satır olmaz)."""
    if not history:
        return
    fields = list(history[0].keys())
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, path)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def load_weights(path, device='cpu'):
    """Ağırlık checkpoint'inden model kurar (karakter seti uyumu kontrol edilir)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt['charset'] != config.CHARS:
        raise ValueError(f'karakter seti uyuşmuyor: {ckpt["charset"]} != {config.CHARS}')
    model = CRNN(**ckpt['model_kwargs']).to(device)
    model.load_state_dict(ckpt['model'])
    return model, ckpt


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, dataset, device, amp_dtype, mask_tr, batch_size=256, num_workers=2):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=ds.collate_fn, worker_init_fn=ds.worker_init_fn, drop_last=False)
    model.eval()
    texts, preds, filenames = [], [], []
    for batch in loader:
        with torch.autocast(device_type=device, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            logits = model(batch['images'].to(device, non_blocking=True))
        preds += greedy_decode(logits.float(), mask_tr=mask_tr)
        texts += batch['texts']
        filenames += batch['filenames']
    return texts, preds, filenames


def evaluate(model, dataset, device, amp_dtype, mask_tr, **kwargs):
    texts, preds, filenames = predict(model, dataset, device, amp_dtype, mask_tr, **kwargs)
    return evaluate_predictions(texts, preds, filenames)


# ---------------------------------------------------------------------------
# Eğitim
# ---------------------------------------------------------------------------
def fit(train_set, val_sets, run_name, epochs=80, batch_size=128, lr=1e-3, min_lr=1e-5,
        weight_decay=1e-4, warmup_epochs=1, head_dropout=0.1, model_kwargs=None, init_from=None,
        resume=False, drive_every=5, num_workers=None, seed=config.SEED,
        drive_dir=None, local_dir=None, sampler=None, eval_before=False, save_weights=True,
        return_model=False, print_every=1):
    """
    train_set:  PlateDataset (train=True, augment_fn ayarlı)
    val_sets:   {'eu': (dataset, mask_tr=False), 'mete': (dataset, True)} -> her biri için best_<ad>.pt
    run_name:   runs/<run_name> altına yazılır
    init_from:  ağırlık checkpoint'i yolu (Aşama 2: ön eğitimden başlamak için)
    resume:     True ise resume.pt'den (önce yerel, yoksa Drive) devam eder
    sampler:    verilirse shuffle kapalı; her epoch set_epoch(epoch) çağrılır (Aşama 2 karışık set)
    eval_before: eğitimden önce val setlerini ölçer (epoch 0; init_from'un doğru yüklendiğini gösterir)
    save_weights: False ise yalnızca log.csv yazılır (çapraz doğrulama koşuları)
    return_model: True ise (history, model) döner
    warmup_epochs: ondalıklı olabilir; ısınma adımı = warmup_epochs * epoch başına adım (en az 1)
    """
    drive_dir = Path(drive_dir or config.RUNS_DIR / run_name)
    local_dir = Path(local_dir or config.LOCAL_RUNS_DIR / run_name)
    drive_dir.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device, amp_dtype, use_scaler = precision_setup()
    if num_workers is None:
        num_workers = min(8, os.cpu_count() or 2)
    model_kwargs = dict(model_kwargs or {})
    model_kwargs['head_dropout'] = head_dropout

    model = CRNN(**model_kwargs).to(device)
    if init_from:
        src_model, _ = load_weights(init_from, device)
        model.load_state_dict(src_model.state_dict())
        model.set_head_dropout(head_dropout)
        print(f'Başlangıç ağırlıkları: {init_from}')

    n_per_epoch = len(sampler) if sampler is not None else len(train_set)
    drop_last = n_per_epoch % batch_size == 1          # yalnızca tek örnekli son batch atılır (BatchNorm)
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
                        num_workers=num_workers, collate_fn=ds.collate_fn, worker_init_fn=ds.worker_init_fn,
                        drop_last=drop_last,
                        pin_memory=device == 'cuda', persistent_workers=num_workers > 0,
                        prefetch_factor=4 if num_workers > 0 else None)
    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    optimizer = build_optimizer(model, lr, weight_decay)
    warmup_steps = max(1, int(round(warmup_epochs * steps_per_epoch)))
    scheduler = build_scheduler(optimizer, warmup_steps, total_steps, lr, min_lr)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    run_config = {'run_name': run_name, 'epochs': epochs, 'batch_size': batch_size, 'lr': lr, 'min_lr': min_lr,
                  'weight_decay': weight_decay, 'warmup_epochs': warmup_epochs, 'head_dropout': head_dropout,
                  'model_kwargs': model_kwargs, 'init_from': str(init_from) if init_from else None,
                  'seed': seed, 'amp_dtype': str(amp_dtype), 'train_size': len(train_set),
                  'val_sets': {k: len(v[0]) for k, v in val_sets.items()}}
    start_epoch, step, history = 1, 0, []
    best = {name: -1.0 for name in val_sets}

    if resume:
        path = local_dir / 'resume.pt'
        if not path.exists():
            path = drive_dir / 'resume.pt'
        if not path.exists():
            raise FileNotFoundError(f'resume.pt bulunamadı: {local_dir} / {drive_dir}')
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if scaler.is_enabled() and state.get('scaler'):
            scaler.load_state_dict(state['scaler'])
        start_epoch, step = state['epoch'] + 1, state['step']
        history, best = state['history'], state['best']
        set_rng_state(state['rng'])
        # Drive'daki dosyaları yerele al (yeni oturumda yerel boş olabilir)
        for f in drive_dir.glob('*.pt'):
            if not (local_dir / f.name).exists():
                shutil.copyfile(f, local_dir / f.name)
        print(f'Devam: {path} -> epoch {start_epoch}')

    print(f'Cihaz {device} | hassasiyet {amp_dtype} | scaler {use_scaler} | worker {num_workers} | '
          f'{steps_per_epoch} adım/epoch | {epochs} epoch | ısınma {warmup_steps} adım')

    if eval_before and start_epoch == 1:
        summaries = []
        for name, (vset, mask_tr) in val_sets.items():
            m = evaluate(model, vset, device, amp_dtype, mask_tr)
            summaries.append(f'{name} plaka {m["plate_acc"]:.4f} dosya {m["file_acc"]:.4f} CER {m["cer"]:.4f}')
        print(f'[  0/{epochs}] eğitimden önce | ' + ' | '.join(summaries))

    def weights_payload(epoch, metrics):
        return {'model': model.state_dict(), 'model_kwargs': model_kwargs, 'charset': config.CHARS,
                'epoch': epoch, 'metrics': metrics, 'run_config': run_config}

    def sync_to_drive():
        for f in local_dir.iterdir():
            if f.suffix in ({'.pt', '.csv'} if save_weights else {'.csv'}) and not f.name.endswith('.tmp'):
                atomic_copy(f, drive_dir / f.name)

    for epoch in range(start_epoch, epochs + 1):
        if sampler is not None and hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        loss_sum, loss_count, inf_batches = 0.0, 0, 0
        for batch in loader:
            images = batch['images'].to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                logits = model(images)
            loss, bad = ctc_loss(logits, batch['targets'], batch['target_lengths'], batch['filenames'])
            if bad:
                inf_batches += 1
            if loss is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            scale_before = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            if not (scaler.is_enabled() and scaler.get_scale() < scale_before):   # adım atlanmadıysa
                scheduler.step()
            step += 1
            loss_sum += loss.item()
            loss_count += 1

        row = {'epoch': epoch, 'step': step, 'lr': optimizer.param_groups[0]['lr'],
               'train_loss': loss_sum / max(1, loss_count), 'inf_batches': inf_batches}
        improved, summaries, metrics_all = [], [], {}
        for name, (vset, mask_tr) in val_sets.items():
            m = evaluate(model, vset, device, amp_dtype, mask_tr)
            metrics_all[name] = {k: m[k] for k in ['plate_acc', 'file_acc', 'cer']}
            row.update({f'{name}_plate_acc': m['plate_acc'], f'{name}_file_acc': m['file_acc'],
                        f'{name}_cer': m['cer']})
            summaries.append(f'{name} plaka {m["plate_acc"]:.4f} dosya {m["file_acc"]:.4f} CER {m["cer"]:.4f}')
            if m['plate_acc'] > best[name]:
                best[name] = m['plate_acc']
                improved.append(name)
                if save_weights:
                    atomic_save(weights_payload(epoch, metrics_all), local_dir / f'best_{name}.pt')
            row[f'{name}_top_conf'] = format_confusions(m['confusions'][:5])
        row['time_s'] = round(time.time() - t0, 1)
        history.append(row)

        if save_weights:
            atomic_save(weights_payload(epoch, metrics_all), local_dir / 'last.pt')
            atomic_save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'scheduler': scheduler.state_dict(),
                         'scaler': scaler.state_dict() if scaler.is_enabled() else None,
                         'epoch': epoch, 'step': step, 'history': history, 'best': best, 'rng': rng_state(),
                         'run_config': run_config}, local_dir / 'resume.pt')
        write_log(history, local_dir / 'log.csv')

        synced = improved or epoch % drive_every == 0 or epoch == epochs
        if synced:
            sync_to_drive()
        else:
            atomic_copy(local_dir / 'log.csv', drive_dir / 'log.csv')   # log küçük, her epoch
        flag = (' *' + ','.join(improved)) if improved else ''
        if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
            print(f'[{epoch:3d}/{epochs}] lr {row["lr"]:.2e} kayıp {row["train_loss"]:.4f} | '
                  + ' | '.join(summaries) + f' | {row["time_s"]:.0f} sn{flag}{" [drive]" if synced else ""}')

    sync_to_drive()
    print(f'Bitti. En iyi plaka doğruluğu: {best} | dosyalar: {drive_dir}')
    return (history, model) if return_model else history
