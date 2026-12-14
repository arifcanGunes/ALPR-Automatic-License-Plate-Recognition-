# Metrikler: plaka bazlı doğruluk, dosya bazlı doğruluk, mikro CER, hata listesi, karışan karakter çiftleri.
from collections import Counter, defaultdict


def edit_ops(gt, pred):
    """Levenshtein mesafesi ve hizalamadaki yerine koyma çiftleri [(gerçek, tahmin), ...]."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    # geriye izleme: yerine koymaları topla
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        cost = 0 if gt[i - 1] == pred[j - 1] else 1
        if dp[i][j] == dp[i - 1][j - 1] + cost:
            if cost:
                pairs.append((gt[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((gt[i - 1], '-'))      # silinen (yutulan) karakter
            i -= 1
        else:
            pairs.append(('-', pred[j - 1]))    # fazladan karakter
            j -= 1
    pairs += [(gt[k], '-') for k in range(i - 1, -1, -1)]
    pairs += [('-', pred[k]) for k in range(j - 1, -1, -1)]
    return dp[n][m], pairs[::-1]


def evaluate_predictions(texts, preds, filenames=None, top_k=10):
    """
    texts: gerçek etiketler, preds: tahminler (aynı sırada).
    plate_acc: önce aynı plaka metnine sahip dosyalarda ortalama, sonra plakalar arası ortalama.
    cer: mikro CER = toplam düzenleme mesafesi / toplam etiket uzunluğu (1'e kırpılmaz).
    """
    filenames = filenames or [str(i) for i in range(len(texts))]
    by_plate = defaultdict(list)
    total_dist, total_len = 0, 0
    errors, confusions = [], Counter()
    for fname, gt, pred in zip(filenames, texts, preds):
        correct = gt == pred
        by_plate[gt].append(correct)
        if not correct:
            dist, pairs = edit_ops(gt, pred)
            total_dist += dist
            confusions.update(pairs)
            errors.append((fname, gt, pred))
        total_len += len(gt)
    n = len(texts)
    return {
        'plate_acc': sum(sum(v) / len(v) for v in by_plate.values()) / max(1, len(by_plate)),
        'file_acc': (n - len(errors)) / max(1, n),
        'cer': total_dist / max(1, total_len),
        'n_files': n,
        'n_plates': len(by_plate),
        'errors': errors,
        'confusions': confusions.most_common(top_k),
    }


def format_confusions(confusions):
    """[(('8','B'), 12), ...] -> '8>B:12  0>D:7 ...'  ('-' = eksik/fazla karakter)"""
    return '  '.join(f'{g}>{p}:{c}' for (g, p), c in confusions)
