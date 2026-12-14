# Güvenli CTC kaybı. Logit'ler float32'ye çevrilir, log_softmax autocast dışında hesaplanır.
# Sonsuz kayıp çıkan örnekler loglanır ve kayıp yalnızca geçerli örneklerle YENİDEN hesaplanır
# (maskeleyip çarpmak 0 * NaN yüzünden bütün batch'in gradyanını bozar).
import torch
import torch.nn.functional as F

import config


def _select_targets(targets, target_lengths, keep):
    """Birleştirilmiş hedeflerden yalnızca keep=True örneklerinkini seçer."""
    ends = torch.cumsum(target_lengths, 0)
    starts = ends - target_lengths
    parts = [targets[s:e] for s, e, k in zip(starts.tolist(), ends.tolist(), keep.tolist()) if k]
    return torch.cat(parts)


def ctc_loss(logits, targets, target_lengths, filenames=None):
    """
    logits:         (T, B, C) ham logit (fp16 olabilir)
    targets:        (sum L,) long, birleştirilmiş
    target_lengths: (B,) long, CPU
    Dönüş: (kayıp ya da None, sonsuz kayıp veren dosya adları listesi)
    Kayıp = her örneğin kaybı kendi etiket uzunluğuna bölünüp ortalaması.
    """
    T, B, _ = logits.shape
    device = logits.device
    with torch.autocast(device_type=device.type, enabled=False):
        log_probs = logits.float().log_softmax(2)
        input_lengths = torch.full((B,), T, dtype=torch.long)
        target_lengths = target_lengths.cpu()
        targets = targets.to(device)

        losses = F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                            blank=config.BLANK_ID, reduction='none', zero_infinity=False)
        finite = torch.isfinite(losses).cpu()
        bad_files = []
        if not finite.all():
            bad_idx = (~finite).nonzero().flatten().tolist()
            bad_files = [filenames[i] if filenames else str(i) for i in bad_idx]
            print(f'UYARI: sonsuz CTC kaybı {len(bad_idx)} örnek: {bad_files[:10]}')
            if not finite.any():
                return None, bad_files
            keep = finite
            losses = F.ctc_loss(log_probs[:, keep.to(device)], _select_targets(targets, target_lengths, keep),
                                input_lengths[keep], target_lengths[keep],
                                blank=config.BLANK_ID, reduction='none', zero_infinity=False)
            target_lengths = target_lengths[keep]

        loss = (losses / target_lengths.to(device).float()).mean()
    return loss, bad_files
