"""Görüntüleri üretir; 8 yöntemi ve kol çıkarma deneylerini ikili + çok sınıflı çalıştırır."""
import argparse
import json
import multiprocessing as mp
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ids.goruntu import uret
from ids.ozellikler import SINIFLAR
from ids.pencere import KUMELER

CNN = {  # ad: (görüntüler, füzyon)
    "RGB + CNN": (["RGB"], "tek"),
    "GAF + CNN": (["GAF"], "tek"),
    "RP + CNN": (["RP"], "tek"),
    "Concatenation Fusion": (["RGB", "GAF", "RP"], "concat"),
    "Equal Weight Fusion": (["RGB", "GAF", "RP"], "esit"),
    "Adaptive Fusion": (["RGB", "GAF", "RP"], "adaptif"),
    "Adaptif RGB+GAF": (["RGB", "GAF"], "adaptif"),
    "Adaptif RGB+RP": (["RGB", "RP"], "adaptif"),
    "Adaptif GAF+RP": (["GAF", "RP"], "adaptif"),
}


def gorev_verisi(liste, gorev, en_az):
    """(etiketler, sınıf adları, küme indeksleri)"""
    if gorev == "ikili":
        siniflar = ["Normal", "Saldırı"]
        y, tut = (liste["sinif"] != "Normal").to_numpy().astype(int), np.ones(len(liste), bool)
    else:
        n = liste["sinif"].value_counts()
        siniflar = [s for s in SINIFLAR if n.get(s, 0) >= en_az]
        y = liste["sinif"].map({s: i for i, s in enumerate(siniflar)}).fillna(-1).to_numpy().astype(int)
        tut = y >= 0
    return y, siniflar, {k: np.flatnonzero(tut & (liste["kume"] == k).to_numpy()) for k in KUMELER}


def istatistik(x):
    """RF/XGBoost girdisi: aynı pencerenin aynı özelliklerinden ortalama, std, min, max."""
    return np.concatenate([x.mean(1), x.std(1), x.min(1), x.max(1)], 1)


def cnn_isi(arg):
    import torch
    from ids.egitim import egit, tahmin
    torch.set_num_threads(1)
    c, a, gorev, ad, tohum = arg
    kayit = c / "kosular" / f"{gorev}_{ad.replace(' ', '_')}_{tohum}.json"
    if kayit.exists():  # yarıda kalan deney kaldığı yerden sürer
        return json.loads(kayit.read_text())
    liste = pd.read_csv(c / "pencere_listesi.csv")
    y, siniflar, idx = gorev_verisi(liste, gorev, a["pencere"]["en_az_pencere"])
    gor, fuzyon = CNN[ad]
    im = [np.load(c / "goruntu" / f"{g}.npy", mmap_mode="r") for g in gor]
    model, gecmis, sure, val = egit(im, y, idx, len(siniflar), fuzyon, a["egitim"], tohum)
    t, w = tahmin(model, im, idx["test"])
    torch.save(model.state_dict(), c / "modeller" / f"{gorev}_{ad.replace(' ', '_')}_{tohum}.pt")
    print(f"{gorev:5s} {ad:22s} tohum={tohum} val macro-F1={val:.4f} {sure:.0f} sn", flush=True)
    r = {"gorev": gorev, "yontem": ad, "tohum": tohum, "egitim_sn": sure, "val_macro_f1": val,
         "gecmis": gecmis, "tahmin": t.tolist(), "agirlik": None if w is None else w.tolist(),
         "parametre": sum(p.numel() for p in model.parameters())}
    kayit.write_text(json.dumps(r))
    return r


def klasik(c, a, x, liste):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from xgboost import XGBClassifier
    b = time.perf_counter()
    f = istatistik(x)
    ozellik_ms = (time.perf_counter() - b) / len(x) * 1000
    sonuc = []
    for gorev in ["ikili", "coklu"]:
        y, siniflar, idx = gorev_verisi(liste, gorev, a["pencere"]["en_az_pencere"])
        for tohum in a["egitim"]["tohumlar"]:
            for ad, m in [
                ("Random Forest", RandomForestClassifier(300, random_state=tohum, n_jobs=-1)),
                ("XGBoost", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                                          colsample_bytree=0.8, tree_method="hist", random_state=tohum, n_jobs=-1)),
            ]:
                b = time.perf_counter()
                m.fit(f[idx["egitim"]], y[idx["egitim"]])
                sure = time.perf_counter() - b
                b = time.perf_counter()
                t = m.predict(f[idx["test"]])
                ms = (time.perf_counter() - b) / len(t) * 1000
                v = f1_score(y[idx["dogrulama"]], m.predict(f[idx["dogrulama"]]), average="macro")
                sonuc.append({"gorev": gorev, "yontem": ad, "tohum": tohum, "egitim_sn": sure, "tahmin_ms": ms,
                              "donusum_ms": ozellik_ms, "val_macro_f1": float(v), "tahmin": t.tolist()})
    return sonuc


def esik_sec(c, a, x, liste):
    """RP eşiği yalnızca doğrulama kümesindeki macro F1 ile seçilir (çok sınıflı görev)."""
    from ids.egitim import egit
    y, siniflar, idx = gorev_verisi(liste, "coklu", a["pencere"]["en_az_pencere"])
    satir = []
    for eps in a["goruntu"]["rp_esik_adaylari"]:
        v = egit([uret("RP", x, eps)], y, idx, len(siniflar), "tek", a["egitim"],
                 a["egitim"]["tohumlar"][0], a["goruntu"]["rp_secim_epoch"])[3]
        satir.append({"esik": eps, "val_macro_f1": v})
        print("RP eşiği", satir[-1], flush=True)
    d = pd.DataFrame(satir)
    d.to_csv(c / "rp_esik.csv", index=False)
    return float(d.loc[d["val_macro_f1"].idxmax(), "esik"])


def tahmin_sureleri(c, a, liste):
    """Sistemde başka iş yokken, test kümesinde pencere başına CNN tahmin süresi (ms)."""
    import torch
    from ids.egitim import tahmin
    from ids.modeller import Model
    sure = {}
    y, siniflar, idx = gorev_verisi(liste, "coklu", a["pencere"]["en_az_pencere"])
    for ad, (gor, fuzyon) in CNN.items():
        im = [np.load(c / "goruntu" / f"{g}.npy", mmap_mode="r") for g in gor]
        m = Model([i.shape[1] for i in im], len(siniflar), fuzyon)
        m.load_state_dict(torch.load(c / "modeller" / f"coklu_{ad.replace(' ', '_')}_{a['egitim']['tohumlar'][0]}.pt"))
        tekrar = []
        for _ in range(4):  # ilk tur ısınmadır
            b = time.perf_counter()
            tahmin(m, im, idx["test"])
            tekrar.append(time.perf_counter() - b)
        sure[ad] = float(np.median(tekrar[1:])) / len(idx["test"]) * 1000
    return sure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ayar", default="config.yaml")
    a = yaml.safe_load(open(ap.parse_args().ayar, encoding="utf8"))
    c = Path(a["cikti"])
    x = np.load(c / "pencereler.npz")["x"]
    liste = pd.read_csv(c / "pencere_listesi.csv")

    esik = c / "rp_esik.csv"
    if esik.exists():
        d = pd.read_csv(esik)
        eps = float(d.loc[d["val_macro_f1"].idxmax(), "esik"])
    else:
        eps = esik_sec(c, a, x, liste)
    for k in ["goruntu", "modeller", "kosular"]:
        (c / k).mkdir(exist_ok=True)
    donusum = {}
    for g in ["RGB", "GAF", "RP"]:
        b = time.perf_counter()
        im = uret(g, x, eps)
        donusum[g] = (time.perf_counter() - b) / len(x) * 1000  # ms / pencere
        np.save(c / "goruntu" / f"{g}.npy", im)
    print("Seçilen RP eşiği:", eps, "| dönüşüm (ms/pencere):", donusum, flush=True)

    sonuc = klasik(c, a, x, liste)
    isler = [(c, a, g, ad, t) for t in a["egitim"]["tohumlar"] for g in ["ikili", "coklu"] for ad in CNN]
    with mp.get_context("spawn").Pool(a["egitim"]["paralel_islem"]) as havuz:
        for r in havuz.imap_unordered(cnn_isi, isler):
            sonuc.append(r)
    sureler = tahmin_sureleri(c, a, liste)
    for r in sonuc:
        if r["yontem"] in CNN:
            r["tahmin_ms"] = sureler[r["yontem"]]
            r["donusum_ms"] = sum(donusum[g] for g in CNN[r["yontem"]][0])

    import sklearn, torch, xgboost
    json.dump({"rp_esik": eps, "donusum_ms": donusum, "ayar": a, "ortam": {
        "python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__, "islemci_cekirdegi": mp.cpu_count(), "gpu": torch.cuda.is_available(),
        "isletim_sistemi": platform.platform()}, "calismalar": sonuc}, open(c / "calismalar.json", "w"))


if __name__ == "__main__":
    main()
