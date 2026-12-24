import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def olc(y, t, siniflar):
    """Precision/Recall/F1 makro ortalamadır. FPR: normal pencerelerin saldırı sayılma oranı."""
    e = np.arange(len(siniflar))
    p, r, f, _ = precision_recall_fscore_support(y, t, labels=e, average=None, zero_division=0)
    cm = confusion_matrix(y, t, labels=e)
    s = {"accuracy": accuracy_score(y, t), "precision": p.mean(), "recall": r.mean(),
         "macro_f1": f.mean(), "fpr": 1 - cm[0, 0] / cm[0].sum()}
    if len(siniflar) == 2:
        s["saldiri_recall"], s["saldiri_f1"] = r[1], f[1]
    return {k: float(v) for k, v in s.items()}, {
        "f1": dict(zip(siniflar, map(float, f))), "recall": dict(zip(siniflar, map(float, r))), "cm": cm.tolist()}
