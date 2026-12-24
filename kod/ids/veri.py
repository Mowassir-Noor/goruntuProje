"""CSV okuma, şema doğrulama ve temizleme."""
from pathlib import Path

import numpy as np
import pandas as pd

from .ozellikler import KANALLAR, KIMLIK, OZELLIKLER, sinif_adi


def _bul(sutunlar, adaylar):
    return next((sutunlar[a] for a in adaylar if a in sutunlar), None)


def sema(yol):
    """Dosyanın sütunlarını ortak adlara eşler; eksik zorunlu sütunda durur."""
    basliklar = pd.read_csv(yol, nrows=0, encoding="latin1").columns
    norm = {}
    for b in basliklar:  # CICIDS2017'de 'Fwd Header Length' iki kez geçer; ilki alınır
        norm.setdefault(b.strip().lower(), b)
    esleme = {}
    for ad, adaylar in KIMLIK.items():
        esleme[ad] = _bul(norm, adaylar)
    for kanal in KANALLAR:
        for ad, adaylar in kanal:
            if adaylar:
                esleme[ad] = _bul(norm, adaylar)
    istege_bagli = {"akis_id"}
    eksik = [a for a, s in esleme.items() if s is None and a not in istege_bagli]
    if eksik:
        raise ValueError(
            f"{Path(yol).name}: eksik sütun {eksik}. Timestamp yoksa bu, zaman sırası "
            "içermeyen MachineLearningCSV sürümü olabilir; GeneratedLabelledFlows gerekir."
        )
    return {a: s for a, s in esleme.items() if s is not None}


def zaman_coz(seri, gun_once=True, ogleden_sonra=True):
    tekil = pd.Series(seri.dropna().unique(), dtype="str")  # aynı damgayı bir kez çöz
    z = pd.to_datetime(tekil.str.strip(), dayfirst=gun_once, format="mixed", errors="coerce")
    if ogleden_sonra:
        am_pm = tekil.str.contains(r"[AP]M", case=False)
        z = z.where(am_pm | ~z.dt.hour.between(1, 7), z + pd.Timedelta(hours=12))
    return seri.map(dict(zip(tekil, z))).astype("datetime64[ns]")


def dosya_oku(yol, ayar):
    """Bir CSV'yi okur ve temizler. (tablo, temizleme sayıları) döndürür."""
    es = sema(yol)
    ham = pd.read_csv(yol, usecols=list(es.values()), encoding="latin1", dtype=str)
    ham = ham.rename(columns={s: a for a, s in es.items()})
    sayim = {"dosya": Path(yol).name, "ham": len(ham)}

    # Tamamen boş satırlar ve dosya içinde tekrarlanan başlık satırları
    bos = ham["etiket"].isna() | (ham["etiket"].str.strip().str.lower() == "label")
    ham = ham[~bos]
    sayim["bos_veya_baslik"] = int(bos.sum())

    t = pd.DataFrame(index=ham.index)
    t["zaman"] = zaman_coz(ham["zaman"], ayar["gun_once"], ayar["ogleden_sonra_duzelt"])
    t["ham_etiket"] = ham["etiket"].str.strip()
    t["sinif"] = t["ham_etiket"].map({e: sinif_adi(e) for e in t["ham_etiket"].unique()})
    t["akis_id"] = ham["akis_id"].str.strip() if "akis_id" in ham else ""
    # Akış kimliği yönden bağımsız "ipA-ipB-portA-portB-protokol" biçimindedir
    t["ip_cifti"] = t["akis_id"].str.split("-").str[:2].str.join("-")
    protokol = pd.to_numeric(ham["protokol"], errors="coerce")
    t["tcp"], t["udp"] = (protokol == 6).astype("float32"), (protokol == 17).astype("float32")
    for o in OZELLIKLER:
        if o not in ("tcp", "udp"):
            t[o] = pd.to_numeric(ham[o], errors="coerce").astype("float64")

    x = t[OZELLIKLER].to_numpy()
    sonsuz, eksik = np.isinf(x).any(1), np.isnan(x).any(1) | t["zaman"].isna().to_numpy()
    sayim["sonsuz"], sayim["eksik"] = int(sonsuz.sum()), int((eksik & ~sonsuz).sum())
    tut = ~(sonsuz | eksik)
    t, ham = t[tut], ham[tut]

    # Birebir tekrar: kimlik sütunları varsa gerçek kopyadır ve silinir. Kimlik yoksa aynı
    # saniyedeki farklı akışlar da aynı görünebilir; bu durumda yalnızca sayılır.
    tekrar = ham.duplicated()
    sayim["tekrar"] = int(tekrar.sum())
    kimlikli = "akis_id" in ham
    sayim["tekrar_silindi"] = bool(kimlikli)
    if kimlikli:
        t = t[~tekrar]
    sayim["kalan"] = len(t)
    t[OZELLIKLER] = t[OZELLIKLER].astype("float32")
    t["dosya"] = Path(yol).stem
    # Kararlı sıralama: bazı dosyalarda çözünürlük dakikadır, dakika içinde CSV sırası korunur
    return t.sort_values("zaman", kind="stable").reset_index(drop=True), sayim


def hepsini_oku(ayar):
    yollar = sorted(Path(ayar["klasor"]).rglob(ayar["dosya_deseni"]))
    if not yollar:
        raise FileNotFoundError(f"{ayar['klasor']} içinde CSV yok. README'deki indirme adımına bakın.")
    tablolar, sayimlar = [], []
    for y in yollar:
        t, s = dosya_oku(y, ayar)
        print(s, flush=True)
        tablolar.append(t)
        sayimlar.append(s)
    return pd.concat(tablolar, ignore_index=True), pd.DataFrame(sayimlar)
