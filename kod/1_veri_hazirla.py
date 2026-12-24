"""CSV -> temiz kayıtlar -> grup bazlı bölme -> ölçekleme -> 32'lik pencereler."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ids.ozellikler import OZELLIKLER, SINIFLAR
from ids.pencere import KUMELER, hazirla
from ids.veri import hepsini_oku

ap = argparse.ArgumentParser()
ap.add_argument("--ayar", default="config.yaml")
a = yaml.safe_load(open(ap.parse_args().ayar, encoding="utf8"))
c = Path(a["cikti"])
c.mkdir(parents=True, exist_ok=True)
(c / "rp_esik.csv").unlink(missing_ok=True)  # veri değişince eski deneyler geçersizdir
shutil.rmtree(c / "kosular", ignore_errors=True)

t, sayim = hepsini_oku(a["veri"])
sayim.to_csv(c / "temizleme.csv", index=False)
t.groupby(["sinif", "ham_etiket"]).size().rename("kayit").to_csv(c / "kayit_dagilimi.csv")

x, liste, olcek, atilan, toplam = hazirla(t, a["bolme"], a["pencere"])
np.savez_compressed(c / "pencereler.npz", x=x)
liste.to_csv(c / "pencere_listesi.csv", index=False)  # bölme listesi ve etiketler
pd.Series(atilan).rename("adet").to_csv(c / "atilan_pencereler.csv", index_label="neden")
pd.DataFrame({"ozellik": OZELLIKLER, "log_min": olcek.alt, "log_aralik": olcek.aralik}).to_csv(
    c / "olcekleyici.csv", index=False)
sira = [s for s in SINIFLAR if s in set(liste["sinif"])]
tablo = lambda s: s.unstack(fill_value=0).reindex(index=sira, columns=KUMELER, fill_value=0)
tablo(toplam).to_csv(c / "pencere_toplam.csv")
dag = tablo(liste.groupby(["sinif", "kume"]).size())
dag.to_csv(c / "pencere_dagilimi.csv")
print(atilan, "\nSınırlama öncesi:\n", tablo(toplam), "\nDeneyde kullanılan:\n", dag, sep="")
