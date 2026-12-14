# Çözümleme: greedy (önce tekrarları birleştir, sonra blank'leri at) ve CTC önek beam search (+ TR format kısıtı).
import math
import re

import numpy as np

import config

TR_PATTERN = re.compile(config.TR_PLATE_REGEX)
TR_MASK_IDS = [config.CHAR_TO_ID[c] for c in config.TR_EXCLUDED_CHARS]


def greedy_decode(logits, mask_tr=False):
    """
    logits: (T, B, C). mask_tr=True ise Q/W/X yasaklanır (sadece TR setlerinde; EU val'de değil).
    Dönüş: B uzunluğunda metin listesi.
    """
    if mask_tr:
        logits = logits.clone()
        logits[:, :, TR_MASK_IDS] = float('-inf')
    best = logits.argmax(2).transpose(0, 1).cpu().tolist()   # (B, T)
    texts = []
    for seq in best:
        chars, prev = [], None
        for idx in seq:
            if idx != prev and idx != config.BLANK_ID:
                chars.append(config.ID_TO_CHAR[idx])
            prev = idx
        texts.append(''.join(chars))
    return texts


def is_valid_tr(text):
    return bool(TR_PATTERN.match(text))


# ---------------------------------------------------------------------------
# TR format önek kontrolü: önek geçerli bir plakaya tamamlanabilir mi?
# Format: il (01-81) + 1 harf & 4-5 rakam | 2 harf & 3-4 rakam | 3 harf & 2-3 rakam
# ---------------------------------------------------------------------------
TR_DIGITS_BY_LETTERS = {1: (4, 5), 2: (3, 4), 3: (2, 3)}
TR_LETTERS = set(config.CHARS[10:]) - set(config.TR_EXCLUDED_CHARS)


def tr_prefix_ok(s):
    if len(s) >= 1 and s[0] not in '012345678':
        return False
    if len(s) >= 2:
        city = s[:2]
        if not city.isdigit() or not ('01' <= city <= '81'):
            return False
    rest = s[2:]
    letters = len(rest) - len(rest.lstrip(''.join(TR_LETTERS)))
    tail = rest[letters:]
    if letters > 3 or (tail and not tail.isdigit()):
        return False
    if tail and letters == 0:
        return False
    if letters and len(tail) > TR_DIGITS_BY_LETTERS[letters][1]:
        return False
    return True


# ---------------------------------------------------------------------------
# CTC önek beam search (log uzayında), isteğe bağlı TR format kısıtı
# ---------------------------------------------------------------------------
def _logsumexp(a, b):
    if a == float('-inf'):
        return b
    if b == float('-inf'):
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_decode_one(log_probs, beam_width=10, top_k=8, constrain_tr=False, mask_tr=False):
    """log_probs: (T, C) numpy, log_softmax. Dönüş: (metin, log olasılık).
    constrain_tr: yalnızca TR formatına uyan önekler genişler; sonunda tam geçerli plaka seçilir,
    hiç yoksa kısıtsız en iyi sonuç döner."""
    NEG = float('-inf')
    T, C = log_probs.shape
    beams = {(): (0.0, NEG)}            # önek -> (blank'le biten, karakterle biten) log olasılık
    for t in range(T):
        row = log_probs[t]
        candidates = [int(c) for c in np.argsort(row)[::-1][:top_k]]
        if config.BLANK_ID not in candidates:
            candidates.append(config.BLANK_ID)
        new = {}

        def add(prefix, pb, pnb):
            ob, onb = new.get(prefix, (NEG, NEG))
            new[prefix] = (_logsumexp(ob, pb), _logsumexp(onb, pnb))

        for prefix, (pb, pnb) in beams.items():
            total = _logsumexp(pb, pnb)
            for c in candidates:
                p = float(row[c])
                if c == config.BLANK_ID:
                    add(prefix, total + p, NEG)
                    continue
                ch = config.ID_TO_CHAR[c]
                if mask_tr and ch in config.TR_EXCLUDED_CHARS:
                    continue
                if prefix and prefix[-1] == c:
                    add(prefix, NEG, pnb + p)                 # tekrar: aynı karakter devam
                    new_prefix = prefix + (c,)
                    if not constrain_tr or tr_prefix_ok(''.join(config.ID_TO_CHAR[i] for i in new_prefix)):
                        add(new_prefix, NEG, pb + p)          # blank'ten sonra aynı karakter: yeni karakter
                else:
                    new_prefix = prefix + (c,)
                    if constrain_tr and not tr_prefix_ok(''.join(config.ID_TO_CHAR[i] for i in new_prefix)):
                        continue
                    add(new_prefix, NEG, total + p)
        beams = dict(sorted(new.items(), key=lambda kv: _logsumexp(*kv[1]), reverse=True)[:beam_width])

    ranked = sorted(((''.join(config.ID_TO_CHAR[i] for i in k), _logsumexp(*v)) for k, v in beams.items()),
                    key=lambda x: x[1], reverse=True)
    if constrain_tr:
        valid = [r for r in ranked if is_valid_tr(r[0])]
        if valid:
            return valid[0]
    return ranked[0]


def beam_decode(logits, beam_width=10, top_k=8, constrain_tr=False, mask_tr=False):
    """logits: (T, B, C) -> B uzunluğunda metin listesi."""
    log_probs = logits.float().log_softmax(2).transpose(0, 1).cpu().numpy()
    return [beam_decode_one(lp, beam_width, top_k, constrain_tr, mask_tr)[0] for lp in log_probs]
