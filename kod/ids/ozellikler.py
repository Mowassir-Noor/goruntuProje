"""Ortak özellik kümesi: RGB, GAF, RP, Random Forest ve XGBoost aynı özellikleri kullanır.

Her satır: (kısa ad, olası CSV sütun adları). İlk ad CICIDS2017, ikincisi CICFlowMeter'ın
yeni sürümüdür. IP, zaman damgası, akış kimliği ve portlar bilerek listede yoktur:
gruplama için saklanır, modele verilmez.
"""

KIRMIZI = [  # Paket boyutu ve trafik hacmi
    ("fwd_paket", ["total fwd packets", "tot fwd pkts", "total fwd packet"]),
    ("bwd_paket", ["total backward packets", "tot bwd pkts", "total bwd packets"]),
    ("fwd_bayt", ["total length of fwd packets", "totlen fwd pkts", "total length of fwd packet"]),
    ("bwd_bayt", ["total length of bwd packets", "totlen bwd pkts", "total length of bwd packet"]),
    ("fwd_boy_max", ["fwd packet length max", "fwd pkt len max"]),
    ("fwd_boy_ort", ["fwd packet length mean", "fwd pkt len mean"]),
    ("bwd_boy_max", ["bwd packet length max", "bwd pkt len max"]),
    ("bwd_boy_ort", ["bwd packet length mean", "bwd pkt len mean"]),
    ("boy_max", ["max packet length", "pkt len max", "packet length max"]),
    ("boy_ort", ["packet length mean", "pkt len mean"]),
    ("boy_std", ["packet length std", "pkt len std"]),
    ("bayt_sn", ["flow bytes/s", "flow byts/s"]),
    ("paket_sn", ["flow packets/s", "flow pkts/s"]),
]
YESIL = [  # Zamansal özellikler
    ("sure", ["flow duration"]),
    ("iat_ort", ["flow iat mean"]),
    ("iat_std", ["flow iat std"]),
    ("iat_max", ["flow iat max"]),
    ("iat_min", ["flow iat min"]),
    ("fwd_iat_ort", ["fwd iat mean"]),
    ("fwd_iat_std", ["fwd iat std"]),
    ("bwd_iat_ort", ["bwd iat mean"]),
    ("bwd_iat_std", ["bwd iat std"]),
    ("aktif_ort", ["active mean"]),
    ("bosta_ort", ["idle mean"]),
]
MAVI = [  # Protokol ve bağlantı özellikleri (tcp/udp, Protocol sütunundan türetilir)
    ("tcp", None),
    ("udp", None),
    ("fin", ["fin flag count", "fin flag cnt"]),
    ("syn", ["syn flag count", "syn flag cnt"]),
    ("rst", ["rst flag count", "rst flag cnt"]),
    ("psh", ["psh flag count", "psh flag cnt"]),
    ("ack", ["ack flag count", "ack flag cnt"]),
    ("urg", ["urg flag count", "urg flag cnt"]),
    ("fwd_baslik", ["fwd header length", "fwd header len"]),
    ("bwd_baslik", ["bwd header length", "bwd header len"]),
    ("fwd_pencere", ["init_win_bytes_forward", "init fwd win byts", "fwd init win bytes"]),
    ("bwd_pencere", ["init_win_bytes_backward", "init bwd win byts", "bwd init win bytes"]),
    ("asagi_yukari", ["down/up ratio"]),
]
KANALLAR = [KIRMIZI, YESIL, MAVI]
OZELLIKLER = [ad for kanal in KANALLAR for ad, _ in kanal]

KIMLIK = {  # yalnızca gruplama, sıralama ve denetim için
    "akis_id": ["flow id"],
    "protokol": ["protocol"],
    "zaman": ["timestamp"],
    "etiket": ["label"],
}

SINIFLAR = ["Normal", "DDoS", "DoS", "PortScan", "Botnet", "BruteForce", "WebAttack"]


def sinif_adi(etiket):
    """CSV etiketini raporun kategorisine çevirir; kategorisi olmayan etiket 'Diger' olur."""
    e = str(etiket).strip().lower()
    if e == "benign":
        return "Normal"
    if "brute force -web" in e or "xss" in e or "sql" in e or "web attack" in e:
        return "WebAttack"
    if "ddos" in e:
        return "DDoS"
    if e.startswith("dos"):
        return "DoS"
    if "portscan" in e:
        return "PortScan"
    if e == "bot":
        return "Botnet"
    if "patator" in e or "bruteforce" in e:
        return "BruteForce"
    return "Diger"  # Heartbleed, Infiltration: 32'lik pencere için çok az kayıt
