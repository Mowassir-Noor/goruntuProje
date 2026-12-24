# Deney sonuçları

Test kümesi, 3 tohumun ortalaması ± standart sapması. Precision ve Recall makro ortalamadır. RP eşiği (doğrulamada seçildi): 0.05


## İkili sınıflandırma


### 3.2 Tek görüntü

| Yöntem | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| RGB + CNN | 0.9751 ± 0.0036 | 0.9703 ± 0.0042 | 0.9775 ± 0.0034 | 0.9736 ± 0.0038 |
| GAF + CNN | 0.9854 ± 0.0039 | 0.9832 ± 0.0041 | 0.9856 ± 0.0043 | 0.9844 ± 0.0042 |
| RP + CNN | 0.9762 ± 0.0103 | 0.9719 ± 0.0122 | 0.9782 ± 0.0088 | 0.9748 ± 0.0108 |


### 3.3 Füzyon

| Yöntem | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| Concatenation Fusion | 0.9834 ± 0.0141 | 0.9804 ± 0.0173 | 0.9850 ± 0.0117 | 0.9824 ± 0.0149 |
| Equal Weight Fusion | 0.9903 ± 0.0025 | 0.9895 ± 0.0040 | 0.9899 ± 0.0020 | 0.9897 ± 0.0027 |
| Adaptive Fusion | 0.9851 ± 0.0036 | 0.9832 ± 0.0049 | 0.9851 ± 0.0027 | 0.9841 ± 0.0038 |


### 3.4 Geleneksel yöntemlerle karşılaştırma

| Yöntem | Accuracy | Macro F1 | Yanlış pozitif oranı |
|---|---|---|---|
| Random Forest | 0.9867 ± 0.0008 | 0.9859 ± 0.0009 | 0.0104 ± 0.0013 |
| XGBoost | 0.9867 ± 0.0008 | 0.9859 ± 0.0009 | 0.0126 ± 0.0013 |
| En başarılı tek görüntü (GAF + CNN) | 0.9854 ± 0.0039 | 0.9844 ± 0.0042 | 0.0133 ± 0.0059 |
| Önerilen adaptif füzyon | 0.9851 ± 0.0036 | 0.9841 ± 0.0038 | 0.0148 ± 0.0026 |


### 3.5 Temsil katkısı

| Kullanılan temsiller | Macro F1 |
|---|---|
| RGB | 0.9736 ± 0.0038 |
| GAF | 0.9844 ± 0.0042 |
| RP | 0.9748 ± 0.0108 |
| RGB+GAF | 0.9897 ± 0.0005 |
| RGB+RP | 0.9835 ± 0.0005 |
| GAF+RP | 0.9879 ± 0.0028 |
| RGB+GAF+RP | 0.9841 ± 0.0038 |


### 3.6 Füzyon ağırlıkları

| Trafik türü | RGB | GAF | RP |
|---|---|---|---|
| Botnet | 0.014 ± 0.015 | 0.529 ± 0.492 | 0.457 ± 0.500 |
| BruteForce | 0.029 ± 0.041 | 0.497 ± 0.435 | 0.475 ± 0.467 |
| DDoS | 0.003 ± 0.003 | 0.606 ± 0.530 | 0.391 ± 0.532 |
| DoS | 0.010 ± 0.009 | 0.560 ± 0.485 | 0.430 ± 0.494 |
| Normal | 0.025 ± 0.042 | 0.710 ± 0.086 | 0.265 ± 0.058 |
| PortScan | 0.013 ± 0.017 | 0.555 ± 0.488 | 0.432 ± 0.502 |
| WebAttack | 0.011 ± 0.010 | 0.538 ± 0.491 | 0.451 ± 0.501 |


### 3.7 İşlem süresi

| Yöntem | Dönüşüm (ms/pencere) | Eğitim (sn) | Tahmin (ms/pencere) |
|---|---|---|---|
| RGB + CNN | 0.006 | 65.5 ± 14.8 | 0.036 |
| GAF + CNN | 0.384 | 140.8 ± 29.1 | 0.114 |
| RP + CNN | 0.281 | 133.9 ± 23.2 | 0.120 |
| Concatenation Fusion | 0.671 | 331.0 ± 72.9 | 0.273 |
| Equal Weight Fusion | 0.671 | 336.2 ± 65.2 | 0.285 |
| Adaptive Fusion | 0.671 | 326.2 ± 62.1 | 0.287 |
| Random Forest | 0.012 | 1.5 ± 0.0 | 0.132 |
| XGBoost | 0.012 | 0.9 ± 0.1 | 0.002 |


### Sınıf bazında F1

| Yöntem | Normal | Saldırı |
|---|---|---|
| Random Forest | 0.982 | 0.989 |
| XGBoost | 0.982 | 0.989 |
| RGB + CNN | 0.967 | 0.980 |
| GAF + CNN | 0.980 | 0.988 |
| RP + CNN | 0.969 | 0.981 |
| Concatenation Fusion | 0.978 | 0.987 |
| Equal Weight Fusion | 0.987 | 0.992 |
| Adaptive Fusion | 0.980 | 0.988 |


## Çok sınıflı sınıflandırma


### 3.2 Tek görüntü

| Yöntem | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| RGB + CNN | 0.9326 ± 0.0353 | 0.8101 ± 0.0031 | 0.7820 ± 0.0245 | 0.7920 ± 0.0178 |
| GAF + CNN | 0.9442 ± 0.0123 | 0.9611 ± 0.0107 | 0.9489 ± 0.0093 | 0.9507 ± 0.0116 |
| RP + CNN | 0.9486 ± 0.0052 | 0.8364 ± 0.0420 | 0.8183 ± 0.0165 | 0.8233 ± 0.0256 |


### 3.3 Füzyon

| Yöntem | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| Concatenation Fusion | 0.9525 ± 0.0055 | 0.9689 ± 0.0057 | 0.9420 ± 0.0083 | 0.9521 ± 0.0079 |
| Equal Weight Fusion | 0.9605 ± 0.0025 | 0.9461 ± 0.0395 | 0.9359 ± 0.0466 | 0.9293 ± 0.0281 |
| Adaptive Fusion | 0.9550 ± 0.0049 | 0.9147 ± 0.0790 | 0.9103 ± 0.0788 | 0.9097 ± 0.0780 |


### 3.4 Geleneksel yöntemlerle karşılaştırma

| Yöntem | Accuracy | Macro F1 | Yanlış pozitif oranı |
|---|---|---|---|
| Random Forest | 0.9865 ± 0.0005 | 0.8599 ± 0.0307 | 0.0007 ± 0.0013 |
| XGBoost | 0.9887 ± 0.0005 | 0.8459 ± 0.0008 | 0.0000 ± 0.0000 |
| En başarılı tek görüntü (GAF + CNN) | 0.9442 ± 0.0123 | 0.9507 ± 0.0116 | 0.0037 ± 0.0013 |
| Önerilen adaptif füzyon | 0.9550 ± 0.0049 | 0.9097 ± 0.0780 | 0.0030 ± 0.0013 |


### 3.5 Temsil katkısı

| Kullanılan temsiller | Macro F1 |
|---|---|
| RGB | 0.7920 ± 0.0178 |
| GAF | 0.9507 ± 0.0116 |
| RP | 0.8233 ± 0.0256 |
| RGB+GAF | 0.9612 ± 0.0148 |
| RGB+RP | 0.8520 ± 0.0606 |
| GAF+RP | 0.9110 ± 0.0838 |
| RGB+GAF+RP | 0.9097 ± 0.0780 |


### 3.6 Füzyon ağırlıkları

| Trafik türü | RGB | GAF | RP |
|---|---|---|---|
| Botnet | 0.023 ± 0.040 | 0.888 ± 0.194 | 0.089 ± 0.154 |
| BruteForce | 0.000 ± 0.000 | 0.999 ± 0.002 | 0.001 ± 0.002 |
| DDoS | 0.009 ± 0.015 | 0.678 ± 0.557 | 0.313 ± 0.542 |
| DoS | 0.013 ± 0.023 | 0.953 ± 0.081 | 0.033 ± 0.058 |
| Normal | 0.000 ± 0.000 | 0.998 ± 0.003 | 0.002 ± 0.003 |
| PortScan | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| WebAttack | 0.001 ± 0.002 | 0.974 ± 0.045 | 0.024 ± 0.042 |


### 3.7 İşlem süresi

| Yöntem | Dönüşüm (ms/pencere) | Eğitim (sn) | Tahmin (ms/pencere) |
|---|---|---|---|
| RGB + CNN | 0.006 | 61.4 ± 11.4 | 0.036 |
| GAF + CNN | 0.384 | 134.9 ± 17.9 | 0.114 |
| RP + CNN | 0.281 | 132.3 ± 12.8 | 0.120 |
| Concatenation Fusion | 0.671 | 313.8 ± 53.6 | 0.273 |
| Equal Weight Fusion | 0.671 | 314.1 ± 55.0 | 0.285 |
| Adaptive Fusion | 0.671 | 319.9 ± 60.5 | 0.287 |
| Random Forest | 0.012 | 1.4 ± 0.1 | 0.126 |
| XGBoost | 0.012 | 2.7 ± 0.3 | 0.005 |


### Sınıf bazında F1

| Yöntem | Normal | DDoS | DoS | PortScan | Botnet | BruteForce | WebAttack |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.982 | 1.000 | 0.989 | 0.996 | 0.133 | 0.964 | 0.955 |
| XGBoost | 0.985 | 1.000 | 0.991 | 0.993 | 0.000 | 0.987 | 0.966 |
| RGB + CNN | 0.921 | 0.998 | 0.857 | 0.982 | 0.000 | 0.862 | 0.924 |
| GAF + CNN | 0.945 | 0.972 | 0.831 | 0.998 | 1.000 | 0.995 | 0.914 |
| RP + CNN | 0.978 | 0.942 | 0.879 | 0.967 | 0.111 | 0.965 | 0.923 |
| Concatenation Fusion | 0.954 | 0.973 | 0.872 | 0.999 | 0.952 | 0.970 | 0.945 |
| Equal Weight Fusion | 0.971 | 0.977 | 0.896 | 0.997 | 0.889 | 0.976 | 0.800 |
| Adaptive Fusion | 0.963 | 0.964 | 0.872 | 0.997 | 0.667 | 1.000 | 0.905 |
