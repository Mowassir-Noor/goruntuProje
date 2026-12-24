"""calismalar.json -> raporun 3. bölümündeki tablolar ve şekiller."""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ids.goruntu import gaf_ham, rgb, rp
from ids.metrik import olc
from ids.ozellikler import OZELLIKLER

deney = importlib.import_module("2_deney")
TEK = ["RGB + CNN", "GAF + CNN", "RP + CNN"]
FUZYON = ["Concatenation Fusion", "Equal Weight Fusion", "Adaptive Fusion"]
KATKI = [("RGB", TEK[0]), ("GAF", TEK[1]), ("RP", TEK[2]), ("RGB+GAF", "Adaptif RGB+GAF"),
         ("RGB+RP", "Adaptif RGB+RP"), ("GAF+RP", "Adaptif GAF+RP"), ("RGB+GAF+RP", "Adaptive Fusion")]
AD = {"ikili": "İkili", "coklu": "Çok sınıflı"}

ap = argparse.ArgumentParser()
ap.add_argument("--ayar", default="config.yaml")
a = yaml.safe_load(open(ap.parse_args().ayar, encoding="utf8"))
c = Path(a["cikti"])
liste = pd.read_csv(c / "pencere_listesi.csv")
j = json.load(open(c / "calismalar.json"))
gorevler = {g: deney.gorev_verisi(liste, g, a["pencere"]["en_az_pencere"]) for g in AD}

satir, sinif_f1, cmler, agirlik = [], [], {}, []
for r in j["calismalar"]:
    y, siniflar, idx = gorevler[r["gorev"]]
    yt = y[idx["test"]]
    m, d = olc(yt, np.array(r["tahmin"]), siniflar)
    kim = {k: r[k] for k in ["gorev", "yontem", "tohum"]}
    satir.append({**kim, **m, "val_macro_f1": r["val_macro_f1"], "egitim_sn": r["egitim_sn"],
                  "tahmin_ms": r["tahmin_ms"], "donusum_ms": r["donusum_ms"]})
    sinif_f1 += [{**kim, "sinif": s, "f1": d["f1"][s], "recall": d["recall"][s]} for s in siniflar]
    cmler.setdefault((r["gorev"], r["yontem"]), []).append(d["cm"])
    if r["yontem"] == "Adaptive Fusion":
        w = pd.DataFrame(r["agirlik"], columns=["RGB", "GAF", "RP"])
        w["sinif"] = liste["sinif"].to_numpy()[idx["test"]]
        agirlik.append(w.assign(gorev=r["gorev"], tohum=r["tohum"]))
ham = pd.DataFrame(satir)
ham.to_csv(c / "metrikler_ham.csv", index=False)
ort = ham.drop(columns="tohum").groupby(["gorev", "yontem"]).agg(["mean", "std"])
ort.columns = ["_".join(k) for k in ort.columns]
ort.to_csv(c / "metrikler_ozet.csv")
sf = pd.DataFrame(sinif_f1).groupby(["gorev", "yontem", "sinif"])["f1"].mean().unstack()
sf.to_csv(c / "sinif_f1.csv")
# Botnet'in test kümesinde çok az penceresi vardır; bu sınıf olmadan makro F1
az = pd.DataFrame(sinif_f1).query("gorev == 'coklu' and sinif != 'Botnet'").groupby(["yontem", "tohum"])["f1"].mean()
az.groupby("yontem").agg(["mean", "std"]).to_csv(c / "macro_f1_botnetsiz.csv")
ag = pd.concat(agirlik)
ag_t = ag.groupby(["gorev", "tohum", "sinif"])[["RGB", "GAF", "RP"]].mean()
ag_o = ag_t.groupby(["gorev", "sinif"]).agg(["mean", "std"])
ag_o.columns = ["_".join(k) for k in ag_o.columns]
ag_o.to_csv(c / "fuzyon_agirliklari.csv")


def h(g, y, k, b=4):
    return f"{ort.loc[(g, y), k + '_mean']:.{b}f} ± {ort.loc[(g, y), k + '_std']:.{b}f}"


def tablo(baslik, kolon, satirlar):
    return "\n".join([f"\n### {baslik}\n", "| " + " | ".join(kolon) + " |", "|" + "---|" * len(kolon)]
                     + ["| " + " | ".join(map(str, s)) + " |" for s in satirlar]) + "\n"


md = [f"# Deney sonuçları\n\nTest kümesi, {len(a['egitim']['tohumlar'])} tohumun ortalaması ± standart sapması. "
      f"Precision ve Recall makro ortalamadır. RP eşiği (doğrulamada seçildi): {j['rp_esik']}\n"]
for g in AD:
    en_iyi = max(TEK, key=lambda y: ort.loc[(g, y), "val_macro_f1_mean"])  # seçim testte değil doğrulamada
    m4 = ["accuracy", "precision", "recall", "macro_f1"]
    k4 = ["Yöntem", "Accuracy", "Precision", "Recall", "Macro F1"]
    md += [f"\n## {AD[g]} sınıflandırma\n",
           tablo("3.2 Tek görüntü", k4, [[y] + [h(g, y, m) for m in m4] for y in TEK]),
           tablo("3.3 Füzyon", k4, [[y] + [h(g, y, m) for m in m4] for y in FUZYON]),
           tablo("3.4 Geleneksel yöntemlerle karşılaştırma", ["Yöntem", "Accuracy", "Macro F1", "Yanlış pozitif oranı"],
                 [[ad] + [h(g, y, m) for m in ["accuracy", "macro_f1", "fpr"]] for ad, y in
                  [("Random Forest", "Random Forest"), ("XGBoost", "XGBoost"),
                   (f"En başarılı tek görüntü ({en_iyi})", en_iyi), ("Önerilen adaptif füzyon", "Adaptive Fusion")]]),
           tablo("3.5 Temsil katkısı", ["Kullanılan temsiller", "Macro F1"], [[ad, h(g, y, "macro_f1")] for ad, y in KATKI]),
           tablo("3.6 Füzyon ağırlıkları", ["Trafik türü", "RGB", "GAF", "RP"],
                 [[s] + [f"{ag_o.loc[(g, s), k + '_mean']:.3f} ± {ag_o.loc[(g, s), k + '_std']:.3f}" for k in ["RGB", "GAF", "RP"]]
                  for s in liste["sinif"].drop_duplicates().sort_values() if (g, s) in ag_o.index]),
           tablo("3.7 İşlem süresi", ["Yöntem", "Dönüşüm (ms/pencere)", "Eğitim (sn)", "Tahmin (ms/pencere)"],
                 [[y] + [h(g, y, "donusum_ms", 3).split(" ±")[0], h(g, y, "egitim_sn", 1), h(g, y, "tahmin_ms", 3).split(" ±")[0]]
                  for y in TEK + FUZYON + ["Random Forest", "XGBoost"]])]
    kol = [s for s in gorevler[g][1]]
    md.append(tablo("Sınıf bazında F1", ["Yöntem"] + kol,
                    [[y] + [f"{sf.loc[(g, y), s]:.3f}" for s in kol] for y in ["Random Forest", "XGBoost"] + TEK + FUZYON]))
(c / "sonuclar.md").write_text("\n".join(md), encoding="utf8")

# --- Şekiller ---
sek = c / "sekiller"
sek.mkdir(exist_ok=True)
for g in AD:
    siniflar = gorevler[g][1]
    for y in ["Adaptive Fusion", "Random Forest", "XGBoost"]:
        cm = np.sum(cmler[(g, y)], 0) / len(cmler[(g, y)])
        o = cm / cm.sum(1, keepdims=True)
        n = len(siniflar)
        fig, ax = plt.subplots(figsize=(1.6 + 0.8 * n, 1.2 + 0.75 * n))
        ax.imshow(o, cmap="Blues", vmin=0, vmax=1)
        for i in range(n):
            for k in range(n):
                ax.text(k, i, f"{cm[i, k]:.0f}\n%{100 * o[i, k]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if o[i, k] > 0.5 else "black")
        ax.set_xticks(range(n), siniflar, rotation=40, ha="right")
        ax.set_yticks(range(n), siniflar)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_title(f"{y} ({AD[g]})", fontsize=10)
        fig.savefig(sek / f"karisiklik_{g}_{y.replace(' ', '_')}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

x = np.load(c / "pencereler.npz")["x"]
oz = "iat_ort"  # GAF/RP şekillerinde gösterilen özellik
k = OZELLIKLER.index(oz)
test = liste[liste["kume"] == "test"]
orn = [alt.index[len(alt) // 2] for s in gorevler["coklu"][1] for _, alt in test[test["sinif"] == s].groupby("sinif")]
fig, ax = plt.subplots(len(orn), 4, figsize=(8.4, 2.05 * len(orn)), squeeze=False)
for i, n in enumerate(orn):
    v = x[n:n + 1]
    ax[i, 0].plot(v[0, :, k], color="#1f5a7a")
    ax[i, 0].set_ylim(-0.03, 1.03)
    ax[i, 1].imshow(rgb(v)[0].transpose(1, 2, 0), interpolation="nearest")
    ax[i, 2].imshow(gaf_ham(v[:, :, k:k + 1])[0, 0], cmap="viridis", vmin=-1, vmax=1)
    ax[i, 3].imshow(rp(v[:, :, k:k + 1], j["rp_esik"])[0, 0], cmap="binary", vmin=0, vmax=255)
    ax[i, 0].set_ylabel(f"{liste.sinif[n]}\n{liste.pencere_id[n]}", fontsize=8)
    for q in range(1, 4):
        ax[i, q].set_xticks([]), ax[i, q].set_yticks([])
for q, b in enumerate([f"{oz} (ölçekli)", "RGB (37 özellik)", f"GAF ({oz})", f"RP ({oz}, ε={j['rp_esik']})"]):
    ax[0, q].set_title(b, fontsize=9)
fig.tight_layout()
fig.savefig(sek / "ornek_goruntuler.png", dpi=180)
plt.close(fig)

# Şekil 4-6: bir DoS penceresinin adım adım dönüşümü
n = orn[gorevler["coklu"][1].index("DoS")] if "DoS" in gorevler["coklu"][1] else orn[-1]
v, kim = x[n:n + 1], f"{liste.pencere_id[n]}, {liste.sinif[n]}"
im = rgb(v)[0].transpose(1, 2, 0)
fig, ax = plt.subplots(1, 4, figsize=(8.4, 2.4))
for q, (b, cm) in enumerate([("R: hacim", "Reds"), ("G: zaman", "Greens"), ("B: bağlantı", "Blues")]):
    ax[q].imshow(im[..., q], cmap=cm, vmin=0, vmax=255, interpolation="nearest")
    ax[q].set_title(b, fontsize=10)
ax[3].imshow(im, interpolation="nearest")
ax[3].set_title("RGB", fontsize=10)
ax[0].set_ylabel(f"32 akış ({kim})", fontsize=7)
for e in ax:
    e.set_xticks([]), e.set_yticks([])
fig.savefig(sek / "sekil4_rgb.png", dpi=180, bbox_inches="tight")
plt.close(fig)
tek = v[:, :, k:k + 1]
for dosya, g2, kw, b in [("sekil5_gaf", gaf_ham(tek)[0, 0], dict(cmap="viridis", vmin=-1, vmax=1), "GAF"),
                         ("sekil6_rp", rp(tek, j["rp_esik"])[0, 0] // 255, dict(cmap="binary", vmin=0, vmax=1), f"RP (ε={j['rp_esik']})")]:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(tek[0, :, 0], marker="o", ms=3, color="#1f5a7a")
    ax[0].set(xlabel="Akış sırası", ylabel=f"{oz} (ölçekli)", ylim=(-0.03, 1.03), title=kim)
    fig.colorbar(ax[1].imshow(g2, **kw), ax=ax[1])
    ax[1].set_title(b)
    fig.savefig(sek / f"{dosya}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

renk = {"RGB": "#1f5a7a", "GAF": "#d9822b", "RP": "#6b9e78"}
for g in AD:
    d = ag_o.loc[g].reindex([s for s in gorevler["coklu"][1] if s in ag_o.loc[g].index])
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(d) + 1.3))
    sol = np.zeros(len(d))
    for r in renk:
        v = d[f"{r}_mean"].to_numpy()
        ax.barh(d.index, v, left=sol, color=renk[r], edgecolor="white", label=r)
        for i, q in enumerate(v):
            if q > 0.06:
                ax.text(sol[i] + q / 2, i, f"{q:.2f}", ha="center", va="center", color="white", fontsize=8)
        sol += v
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Ortalama füzyon ağırlığı (test)")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(sek / f"fuzyon_agirliklari_{g}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
print((c / "sonuclar.md").read_text(encoding="utf8"))
