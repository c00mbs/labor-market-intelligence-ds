"""Evaluation metrics from scratch. No third-party dependencies."""
from __future__ import annotations
import math
from collections import Counter, defaultdict

def accuracy(y_true, y_pred) -> float:
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0

def confusion_matrix(y_true, y_pred, labels=None) -> dict:
    labels = labels or sorted(set(y_true) | set(y_pred), key=str)
    matrix = {str(a): {str(b): 0 for b in labels} for a in labels}
    for a, b in zip(y_true, y_pred):
        matrix[str(a)][str(b)] += 1
    return {"labels": [str(x) for x in labels], "matrix": matrix}

def precision_recall_f1(y_true, y_pred, labels=None) -> dict:
    labels = labels or sorted(set(y_true) | set(y_pred), key=str)
    per = {}
    for lab in labels:
        tp = sum(a == lab and b == lab for a, b in zip(y_true, y_pred))
        fp = sum(a != lab and b == lab for a, b in zip(y_true, y_pred))
        fn = sum(a == lab and b != lab for a, b in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[str(lab)] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    macro = {k: sum(v[k] for v in per.values()) / len(per) if per else 0.0
             for k in ("precision", "recall", "f1")}
    total_support = sum(v["support"] for v in per.values()) or 1
    weighted_f1 = sum(v["f1"] * v["support"] for v in per.values()) / total_support
    return {"per_class": per, "macro": macro, "weighted_f1": weighted_f1}

def classification_report(y_true, y_pred) -> dict:
    prf = precision_recall_f1(y_true, y_pred)
    return {"accuracy": accuracy(y_true, y_pred), **prf,
            "confusion": confusion_matrix(y_true, y_pred), "n": len(y_true)}

def roc_auc(y_true, y_value) -> float:
    """Rank-based AUC (Mann-Whitney), ties handled by average ranks."""
    pairs = sorted(zip(y_value, y_true), key=lambda x: x[0])
    ranks: dict[int, float] = {}
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j+1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j+1):
            ranks[k] = avg
        i = j + 1
    pos = [ranks[i] for i, (_, y) in enumerate(pairs) if y == 1]
    neg = len(pairs) - len(pos)
    if not pos or not neg:
        return 0.5
    return (sum(pos) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * neg)

def log_loss(y_true, y_prob, eps: float = 1e-15) -> float:
    total = 0.0
    for y, p in zip(y_true, y_prob):
        p = min(max(p, eps), 1 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(y_true) if y_true else 0.0

def mae(y_true, y_pred) -> float:
    return sum(abs(a-b) for a, b in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0

def rmse(y_true, y_pred) -> float:
    return math.sqrt(sum((a-b)**2 for a, b in zip(y_true, y_pred)) / len(y_true)) if y_true else 0.0

def r2(y_true, y_pred) -> float:
    if not y_true:
        return 0.0
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((a-mean)**2 for a in y_true)
    ss_res = sum((a-b)**2 for a, b in zip(y_true, y_pred))
    return 1 - ss_res / ss_tot if ss_tot else 0.0

def mape(y_true, y_pred) -> float:
    vals = [abs(a-b)/abs(a) for a, b in zip(y_true, y_pred) if a != 0]
    return sum(vals)/len(vals) if vals else 0.0

def regression_report(y_true, y_pred) -> dict:
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred),
            "r2": r2(y_true, y_pred), "mape": mape(y_true, y_pred), "n": len(y_true)}

def coverage(y_true, lower, upper) -> float:
    return sum(lo <= y <= hi for y, lo, hi in zip(y_true, lower, upper)) / len(y_true) if y_true else 0.0

def mean_interval_width(lower, upper) -> float:
    return sum(hi-lo for lo, hi in zip(lower, upper)) / len(lower) if lower else 0.0

def quantile(values, q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = q * (len(s)-1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return s[int(pos)]
    return s[lo] * (hi-pos) + s[hi] * (pos-lo)

def stratified_split(items, label_fn, test_frac=0.25, seed=42):
    """Deterministic stratified split using a tiny LCG shuffle per class."""
    import random
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in items:
        groups[label_fn(item)].append(item)
    train, test = [], []
    for lab in sorted(groups, key=str):
        group = list(groups[lab]); rng.shuffle(group)
        n_test = max(1, round(len(group)*test_frac)) if len(group) > 1 else 0
        test.extend(group[:n_test]); train.extend(group[n_test:])
    rng.shuffle(train); rng.shuffle(test)
    return train, test

def round_floats(obj, ndigits=4):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, ndigits) for v in obj]
    return obj
