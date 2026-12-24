import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from ids.goruntu import gaf_ham, rgb, rp
from ids.modeller import Model
from ids.ozellikler import OZELLIKLER, sinif_adi
from ids.pencere import bol, gruplara_ayir, hazirla, ortak_akislari_at
from ids.veri import sema, zaman_coz

P = dict(uzunluk=32, adim=32, grup_pencere=5, min_saldiri_orani=0.5, sinif_basina_en_cok=10**6,
         normal_en_cok=10**6, en_az_pencere=1)
B = dict(akis_zaman_asimi_sn=120, oranlar=[0.7, 0.15, 0.15], tohum=1)
X = np.random.default_rng(0).random((4, 32, len(OZELLIKLER))).astype("float32")


def tablo(n=20000):
    r = np.random.default_rng(0)
    t = pd.DataFrame(r.random((n, len(OZELLIKLER))) * 1000, columns=OZELLIKLER).astype("float32")
    t["zaman"] = pd.Timestamp("2017-07-05 09:00") + pd.to_timedelta(np.arange(n), "s")
    t["sinif"] = "Normal"
    t.loc[4000:9000, "sinif"] = "DoS"
    t.loc[9001:12000, "sinif"] = "PortScan"
    t["ham_etiket"], t["dosya"], t["ip_cifti"] = t["sinif"], "d", r.choice(["a", "b"], n)
    t["akis_id"] = np.char.add("k", (np.arange(n) // 40 * 20 + r.integers(0, 40, n)).astype(str))  # yakın tekrarlar
    return t


def test_gaf_pyts_ile_ayni():
    from pyts.image import GramianAngularField
    k = X[:, :, 5]
    ref = GramianAngularField(image_size=32, sample_range=None).fit_transform(2 * k.astype("float64") - 1)
    np.testing.assert_allclose(gaf_ham(X)[:, 5], ref, atol=1e-5)


def test_rp_pyts_ile_ayni():
    from pyts.image import RecurrencePlot
    ref = RecurrencePlot(threshold=0.1).fit_transform(X[:, :, 5])
    im = rp(X, 0.1)
    np.testing.assert_array_equal(im[:, 5] // 255, ref)
    assert (np.diagonal(im, axis1=2, axis2=3) == 255).all()


def test_rgb_rapor_ornegi():
    x = np.zeros((1, 32, len(OZELLIKLER)), "float32")
    x[..., 0], x[..., 13], x[..., 24] = 0.2, 0.6, 0.8  # her kanalın ilk özelliği
    im = rgb(x)
    assert tuple(im[0, :, 0, 0]) == (51, 153, 204)
    assert (im[0, :, :, 13:] == 0).all()


def test_bolme():
    t = tablo()
    t["akis_id"] = np.arange(len(t)).astype(str)  # oranı ölçmek için ortak akış elemesi devre dışı
    x, l, *_ = hazirla(t, B, P)
    assert l.groupby("grup")["kume"].nunique().max() == 1
    assert l["pencere_id"].is_unique and x.shape[1:] == (32, len(OZELLIKLER))
    assert x.min() >= 0 and x.max() <= 1
    assert abs((l["kume"] == "egitim").mean() - 0.7) < 0.06
    assert (l.groupby("sinif")["kume"].nunique() == 3).all()  # her sınıf üç kümede de var
    assert (l["bitis"] > l["baslangic"]).all()


def test_ortak_akis_elenir():
    t = bol(gruplara_ayir(tablo(), P), B, P)
    assert _yakin_ortak(t) > 0
    t, n = ortak_akislari_at(t, 120)
    assert n > 0 and _yakin_ortak(t) == 0


def _yakin_ortak(t):
    """Farklı kümelerde, 120 sn içinde aynı akış kimliğini taşıyan kayıt çifti sayısı."""
    m = t[["akis_id", "kume", "zaman"]].merge(t[["akis_id", "kume", "zaman"]], on="akis_id")
    return ((m["kume_x"] < m["kume_y"]) & ((m["zaman_x"] - m["zaman_y"]).abs().dt.total_seconds() <= 120)).sum()


def test_olcek_yalniz_egitimden():
    ham = tablo()
    alt = hazirla(ham.copy(), B, P)[2].alt
    g = bol(gruplara_ayir(ham.copy(), P), B, P)
    ham.loc[g.index[g["kume"] == "test"], OZELLIKLER[0]] = -1e9  # testteki uç değer
    np.testing.assert_allclose(alt, hazirla(ham, B, P)[2].alt)


def test_adaptif_agirliklar():
    im = [torch.rand(5, c, 32, 32) for c in (3, 37, 37)]
    y, w = Model([3, 37, 37], 7, "adaptif")(im)
    assert y.shape == (5, 7) and torch.allclose(w.sum(1), torch.ones(5))
    assert not torch.allclose(w[0], w[1], atol=1e-7)
    assert Model([3, 37, 37], 7, "concat")(im)[0].shape == (5, 7)


def test_zaman_ve_etiket():
    z = zaman_coz(pd.Series(["5/7/2017 1:30", "05/07/2017 09:30:10"]))
    assert z[0] == pd.Timestamp("2017-07-05 13:30") and z[1] == pd.Timestamp("2017-07-05 09:30:10")
    assert [sinif_adi(e) for e in ["BENIGN", "DDoS", "DoS Hulk", "PortScan", "Bot", "FTP-Patator",
                                   "Web Attack \x96 XSS", "Heartbleed"]] == \
        ["Normal", "DDoS", "DoS", "PortScan", "Botnet", "BruteForce", "WebAttack", "Diger"]


def test_zaman_damgasi_yoksa_durur(tmp_path):
    (tmp_path / "a.csv").write_text("Flow Duration,Label\n1,BENIGN\n")
    with pytest.raises(ValueError, match="GeneratedLabelledFlows"):
        sema(tmp_path / "a.csv")
