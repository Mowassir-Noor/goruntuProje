import copy
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .modeller import Model


def _yigin(goruntuler, i):
    return [torch.from_numpy(np.asarray(g[i])).float().div_(255) for g in goruntuler]


@torch.no_grad()
def tahmin(model, goruntuler, idx, batch=256):
    model.eval()
    ys, ws = [], []
    for b in range(0, len(idx), batch):
        lg, w = model(_yigin(goruntuler, idx[b:b + batch]))
        ys.append(lg.argmax(1).numpy())
        if w is not None:
            ws.append(w.numpy())
    return np.concatenate(ys), (np.concatenate(ws) if ws else None)


def egit(goruntuler, y, idx, sinif, fuzyon, a, tohum, epoch=None):
    """Adam + CrossEntropy. Doğrulama macro F1'i en yüksek epoch'un ağırlıkları saklanır;
    test kümesi eğitimde ve seçimde kullanılmaz."""
    torch.manual_seed(tohum)
    rng = np.random.default_rng(tohum)
    model = Model([g.shape[1] for g in goruntuler], sinif, fuzyon)
    opt = torch.optim.Adam(model.parameters(), lr=a["ogrenme_orani"])
    kayip_f, yt = nn.CrossEntropyLoss(), torch.from_numpy(y).long()
    en_iyi, durum, gecmis, bas = -1.0, None, [], time.perf_counter()
    for e in range(epoch or a["epoch"]):
        model.train()
        sira, top = rng.permutation(idx["egitim"]), 0.0
        for b in range(0, len(sira), a["batch_size"]):
            i = np.sort(sira[b:b + a["batch_size"]])
            opt.zero_grad()
            kayip = kayip_f(model(_yigin(goruntuler, i))[0], yt[i])
            kayip.backward()
            opt.step()
            top += kayip.item() * len(i)
        d = idx["dogrulama"]
        f = f1_score(y[d], tahmin(model, goruntuler, d)[0], average="macro", labels=np.arange(sinif), zero_division=0)
        gecmis.append({"epoch": e + 1, "kayip": top / len(sira), "val_macro_f1": float(f)})
        if f > en_iyi:
            en_iyi, durum = f, copy.deepcopy(model.state_dict())
    model.load_state_dict(durum)
    return model, gecmis, time.perf_counter() - bas, float(en_iyi)
