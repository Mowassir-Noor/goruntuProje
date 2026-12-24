"""Grup bazlı bölme, eğitimde ölçekleme ve her kümede pencereleme (Şekil 2'deki sıra)."""
import numpy as np
import pandas as pd

from .ozellikler import OZELLIKLER, SINIFLAR

KUMELER = ["egitim", "dogrulama", "test"]


def gruplara_ayir(t, p):
    """Akış = aynı dosyada aynı iki IP arasındaki trafik (IP yoksa dosya). Akış, art arda gelen
    kayıtlardan oluşan gruplara kesilir; bir grup yalnızca tek bir kümeye girebilir."""
    akis = t.groupby(["dosya", "ip_cifti"], sort=False)
    t["akis_no"] = akis.ngroup().astype("int32")
    boy = p["uzunluk"] * p["grup_pencere"]
    t["grup"] = t["akis_no"].astype("int64") * 1_000_000 + akis.cumcount() // boy
    return t


def bol(t, ayar, p):
    """Her dosyadaki her etiketin (ör. çarşamba, DoS Hulk) grupları zamana göre sıralanır:
    ilk %70 eğitim, sonraki %15 doğrulama, son %15 test. Her saldırı üç kümede de bulunur,
    ama komşu zaman dilimleri yalnızca iki sınırda birbirine değer."""
    saldiri = t[t["sinif"] != "Normal"].groupby(["grup", "ham_etiket"]).size()
    saldiri = saldiri[saldiri >= p["uzunluk"] * p["min_saldiri_orani"]]
    baskin = saldiri.reset_index(name="n").sort_values("n").drop_duplicates("grup", keep="last")
    g = t.groupby("grup").agg(n=("sinif", "size"), zaman=("zaman", "min"), dosya=("dosya", "first"))
    g["etiket"] = baskin.set_index("grup")["ham_etiket"].reindex(g.index).fillna("Normal")
    g = g.sort_values("zaman", kind="stable")
    alt = g.groupby(["dosya", "etiket"])["n"]
    pay = (alt.cumsum() - g["n"] / 2) / alt.transform("sum")
    g["kume"] = np.array(KUMELER)[np.searchsorted(np.cumsum(ayar["oranlar"])[:2], pay.to_numpy())]
    t["kume"] = t["grup"].map(g["kume"])
    return t


def ortak_akislari_at(t, saniye):
    """CICFlowMeter uzun bir bağlantıyı aynı kimlikle birkaç kayda böler. Aynı akış kimliği
    önceki bir kümede en çok `saniye` uzaklıkta görülmüşse kayıt doğrulama/testten çıkarılır.
    Daha uzak tekrarlar port numarasının yeniden kullanılmasıdır ve ayrı bağlantı sayılır."""
    if (t["akis_id"] == "").all():
        return t, 0
    anahtar, at = ["dosya", "akis_id"], np.zeros(len(t), bool)
    for i in (1, 2):
        sol = t.loc[t["kume"] == KUMELER[i], anahtar + ["zaman"]].reset_index().sort_values("zaman")
        sag = t.loc[t["kume"].isin(KUMELER[:i]), anahtar + ["zaman"]].sort_values("zaman").assign(var=True)
        e = pd.merge_asof(sol, sag, on="zaman", by=anahtar, direction="nearest",
                          tolerance=pd.Timedelta(seconds=saniye))
        at[e.loc[e["var"].notna(), "index"].to_numpy()] = True
    return t[~at].reset_index(drop=True), int(at.sum())


class Olcekleyici:
    """log + min-max. Yalnızca eğitim kayıtlarından öğrenilir, çıktı [0,1] aralığına kırpılır."""

    @staticmethod
    def _log(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def ogren(self, x):
        z = self._log(x)
        self.alt, ust = z.min(0), z.max(0)
        self.aralik = np.where(ust > self.alt, ust - self.alt, 1.0)
        return self

    def uygula(self, x):
        return np.clip((self._log(x) - self.alt) / self.aralik, 0, 1).astype("float32")


def pencerele(t, p):
    """Her grubun içinde zaman sıralı pencereler. Döner: kayıt indeksleri (N,32) ve liste."""
    L, idx, satir, atilan = p["uzunluk"], [], [], {"karisik_oran": 0, "coklu_saldiri": 0, "diger_sinif": 0}
    sinif = t["sinif"].to_numpy()
    for grup, konum in t.groupby("grup", sort=False).indices.items():
        for b in range(0, len(konum) - L + 1, p["adim"]):
            i = konum[b:b + L]
            s = sinif[i]
            turler = set(s) - {"Normal"}
            if "Diger" in turler:
                atilan["diger_sinif"] += 1
                continue
            if len(turler) > 1:
                atilan["coklu_saldiri"] += 1
                continue
            oran = float(np.mean(s != "Normal"))
            if 0 < oran < p["min_saldiri_orani"]:
                atilan["karisik_oran"] += 1
                continue
            idx.append(i)
            satir.append((grup, turler.pop() if turler else "Normal", oran))
    liste = pd.DataFrame(satir, columns=["grup", "sinif", "saldiri_orani"])
    idx = np.array(idx)
    ilk, son = idx[:, 0], idx[:, -1]
    for s in ["kume", "dosya", "akis_no"]:
        liste[s] = t[s].to_numpy()[ilk]
    liste["baslangic"], liste["bitis"] = t["zaman"].to_numpy()[ilk], t["zaman"].to_numpy()[son]
    return idx, liste, atilan


def sinirla(liste, p, ayar):
    """Sınıf başına üst sınır; %70/15/15 oranı korunur. Seçilen satır numaralarını döndürür."""
    rng, sec = np.random.default_rng(ayar["tohum"]), []
    for (s, k), alt in liste.groupby(["sinif", "kume"]):
        ust = p["normal_en_cok"] if s == "Normal" else p["sinif_basina_en_cok"]
        ust = int(round(ust * ayar["oranlar"][KUMELER.index(k)]))
        i = alt.index.to_numpy()
        sec.append(i if len(i) <= ust else rng.choice(i, ust, replace=False))
    return np.sort(np.concatenate(sec))


def hazirla(t, ayar, p):
    """Tüm sıra: grup -> bölme -> ölçekleme -> pencere."""
    t = bol(gruplara_ayir(t.reset_index(drop=True), p), ayar, p)
    t, ortak = ortak_akislari_at(t, ayar["akis_zaman_asimi_sn"])
    olcek = Olcekleyici().ogren(t.loc[t["kume"] == "egitim", OZELLIKLER].to_numpy())
    idx, liste, atilan = pencerele(t, p)
    atilan["onceki_kumeyle_ortak_akis_kaydi"] = ortak
    toplam = liste.groupby(["sinif", "kume"]).size()
    sec = sinirla(liste, p, ayar)
    idx, liste = idx[sec], liste.iloc[sec].reset_index(drop=True)
    liste.insert(0, "pencere_id", [f"P{i:06d}" for i in range(len(liste))])
    x = olcek.uygula(t[OZELLIKLER].to_numpy()[idx.ravel()]).reshape(len(idx), p["uzunluk"], -1)
    bilinmeyen = set(liste["sinif"]) - set(SINIFLAR)
    assert not bilinmeyen, bilinmeyen
    return x, liste, olcek, atilan, toplam
