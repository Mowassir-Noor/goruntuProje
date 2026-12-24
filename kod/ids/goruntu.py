"""Bir trafik penceresinin (32 akış x 37 özellik, [0,1]) üç görüntüsü. Çıktı uint8.

RGB : satır = akış (zaman), sütun = kanalın özelliği, kalan sütunlar sıfır -> (3,32,32)
GAF : G_ij = cos(phi_i + phi_j), phi = arccos(2x-1); özellik başına bir kanal -> (37,32,32)
RP  : |x_i - x_j| <= eps ise 1; özellik başına bir kanal -> (37,32,32)

GAF ve RP'de her özellik ayrı kanaldır; böylece üç temsil de aynı ortak özellik kümesini taşır.
"""
import numpy as np

from .ozellikler import KANALLAR


def rgb(x, boyut=32):
    im = np.zeros((len(x), 3, x.shape[1], boyut), "uint8")
    b = 0
    for k, kanal in enumerate(KANALLAR):
        n = len(kanal)
        im[:, k, :, :n] = np.round(x[:, :, b:b + n] * 255)
        b += n
    return im


def gaf_ham(x):
    """GASF, [-1,1]. cos(a+b) = cos a cos b - sin a sin b."""
    c = np.swapaxes(2 * x - 1, 1, 2)
    s = np.sqrt(np.clip(1 - c * c, 0, 1))
    return c[..., :, None] * c[..., None, :] - s[..., :, None] * s[..., None, :]


def gaf(x):
    return np.round((np.clip(gaf_ham(x), -1, 1) + 1) * 127.5).astype("uint8")


def rp(x, eps):
    s = np.swapaxes(x, 1, 2)
    return ((np.abs(s[..., :, None] - s[..., None, :]) <= eps) * 255).astype("uint8")


def uret(ad, x, eps=None, parca=512):
    f = {"RGB": rgb, "GAF": gaf, "RP": lambda v: rp(v, eps)}[ad]
    return np.concatenate([f(x[i:i + parca]) for i in range(0, len(x), parca)])
