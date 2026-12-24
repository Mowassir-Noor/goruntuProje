"""CNN kolu (Şekil 7) ve füzyon modelleri."""
import torch
from torch import nn


class Kol(nn.Module):
    """32x32xC -> Conv16 -> Pool -> Conv32 -> Pool -> Global Avg -> 32 özellik."""

    def __init__(self, c):
        super().__init__()
        self.ag = nn.Sequential(
            nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x):
        return self.ag(x)


class Model(nn.Module):
    """fuzyon: tek | concat | esit | adaptif. Softmax, CrossEntropyLoss'un içindedir."""

    def __init__(self, kanallar, sinif, fuzyon):
        super().__init__()
        assert (fuzyon == "tek") == (len(kanallar) == 1)
        self.kollar = nn.ModuleList(Kol(c) for c in kanallar)
        self.fuzyon, m = fuzyon, len(kanallar)
        if fuzyon == "adaptif":  # her örnek için ağırlık üreten küçük sinir ağı
            self.kapi = nn.Sequential(nn.Linear(32 * m, 16), nn.ReLU(), nn.Linear(16, m))
        self.sinif = nn.Linear(32 * m if fuzyon == "concat" else 32, sinif)

    def forward(self, xs):
        """(logit, ağırlık) döndürür; ağırlık yalnızca adaptif füzyonda vardır."""
        h = torch.stack([k(x) for k, x in zip(self.kollar, xs)], 1)  # (B, M, 32)
        w = None
        if self.fuzyon == "adaptif":
            w = torch.softmax(self.kapi(h.flatten(1)), 1)
            z = (w[:, :, None] * h).sum(1)
        elif self.fuzyon == "concat":
            z = h.flatten(1)
        else:  # esit: ortalama; tek: kolun kendisi
            z = h.mean(1)
        return self.sinif(z), w
