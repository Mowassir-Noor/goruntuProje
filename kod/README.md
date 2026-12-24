# Çoklu Görüntü Dönüşümü ve Adaptif Füzyon ile Ağ Saldırısı Tespiti

BMT426 Görüntü İşleme projesi. 32 akışlık trafik pencereleri RGB, GAF ve Recurrence Plot
görüntülerine çevrilir. Her görüntüden küçük bir CNN ile 32 özellik çıkarılır ve bunlar üç
yöntemle birleştirilir: concatenation, eşit ağırlık, adaptif ağırlık. Random Forest ve XGBoost
aynı pencerelerle karşılaştırma için çalıştırılır.

## Veri

CICIDS2017, **GeneratedLabelledFlows** sürümü: https://www.unb.ca/cic/datasets/ids-2017.html

UNB sayfası indirme için bir form ister. Deneylerde Hugging Face'teki kopya kullanılmıştır:
https://huggingface.co/datasets/bencorn/CICIDS2017 (`csvs/GeneratedLabelledFlows.zip`,
SHA-256 `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a`)

Zip'i açıp CSV'leri `veri/GeneratedLabelledFlows/` altına koyun. `MachineLearningCSV` sürümünde
zaman damgası olmadığı için program onu kabul etmez.

## Çalıştırma

```bash
pip install -r requirements.txt
python -m pytest -q tests        # GAF/RP'nin pyts ile aynı olduğunu ve veri sızıntısını denetler
python 1_veri_hazirla.py         # temizleme, bölme, ölçekleme, pencereleme
python 2_deney.py                # görüntü üretimi ve tüm modeller
python 3_sonuc.py                # rapor tabloları (sonuclar/sonuclar.md) ve şekiller
```

Google Colab için `proje.ipynb` aynı adımları çalıştırır. Bütün ayarlar `config.yaml` içindedir.

Deneyin tamamı 4 çekirdekli bir işlemcide yaklaşık bir saat sürer, GPU kullanılmaz. Yarıda kesilirse
`2_deney.py` yeniden çalıştırıldığında kaldığı yerden devam eder. Teslim edilen sonuçlar
`sonuclar/` klasöründedir; büyük görüntü dizileri (`sonuclar/goruntu/`) yer kaplamaması için
eklenmemiştir ve `2_deney.py` tarafından yeniden üretilir.

## Dosyalar

| Dosya | İçerik | Rapor bölümü |
|---|---|---|
| `ids/ozellikler.py` | Ortak özellikler, RGB kanalları, sınıf eşlemesi | 1.1, 1.4.1 |
| `ids/veri.py` | CSV okuma, şema kontrolü, temizleme | 1.2 |
| `ids/pencere.py` | Grup bazlı bölme, ölçekleme, pencereleme | 1.2, 1.3 |
| `ids/goruntu.py` | RGB, GAF, RP | 1.4 |
| `ids/modeller.py` | CNN ve füzyon modelleri | 1.5 - 1.7 |
| `ids/egitim.py`, `ids/metrik.py` | Eğitim ve metrikler | 2.2, 2.4 |

## Önemli kararlar

- **Grup ve bölme:** Aynı dosyada aynı iki IP arasındaki trafik zamana göre sıralanır ve art arda
  160 kayıtlık gruplara kesilir. Bir grup tek bir kümeye girer. Her dosyadaki her etiketin ilk
  %70'i eğitim, sonraki %15'i doğrulama, son %15'i testtir. Aynı akış kimliğini önceki bir
  kümeyle en çok 120 saniye arayla paylaşan kayıtlar doğrulama ve testten çıkarılır.
- **Pencere etiketi:** Birden fazla saldırı türü içeren pencere atılır. Saldırı ile normal trafik
  karışıksa saldırı oranı en az %50 olmalıdır, daha azı atılır.
- **Modele verilmeyenler:** IP, port, zaman damgası ve akış kimliği.
- **GAF ve RP:** 37 ortak özelliğin her biri ayrı kanaldır. Raporun şeklindeki tek özellikli
  örnekte C=1'dir; burada tüm yöntemlerin aynı özellik kümesini görmesi için C=37 kullanılır.
- **Seçimler:** RP eşiği ve en iyi epoch yalnızca doğrulama kümesiyle seçilir.
- **Zaman:** CSV'lerde AM/PM yoktur, 01-07 arası saatler öğleden sonra kabul edilir. Bazı
  dosyalarda çözünürlük dakikadır; dakika içinde CSV sırası korunur.
- **Heartbleed ve Infiltration** 32'lik pencereler için çok az kayıt içerdiğinden kullanılmaz.
