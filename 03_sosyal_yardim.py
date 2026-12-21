"""
03_sosyal_yardim.py  |  Sosyal yardım: kimin alması gerekiyor?
=============================================================

Soru: "Yardıma ihtiyacım var" diyen ama yardım ALMAYAN hanelerin ne kadarı, bugün yardım alanlara
benziyor? Yani idarenin mevcut uygulamasına göre bu hanelerden hangileri yardım almalı?

Adımlar
    1. Politikayı öğren: yardım ALAN haneler (B19a) hangi özellikleri taşıyor? Random Forest, LightGBM ve MLP
       5 katlı çapraz doğrulamayla karşılaştırılır. Yön kısıtı: ihtiyaç göstergeleri (işsiz, kronik hasta,
       engelli, kömürle ısınma ...) olasılığı düşüremez; araç, site, SES olasılığı artıramaz.
    2. Talep edenlere uygula: ihtiyacı olduğunu söyleyip yardım almayan hanelere modelin olasılığı
       = yardım alanlara benzerlik.
    3. Grupla: benzerlik üzerinde K-Means (k=4) -> Acil / Almalı / Alsa iyi olur / Gerekmiyor.
       Aynı sınırlar yardım alanlara uygulanır: alıyor ama alanlara benzemiyor VE "ihtiyacım yok" diyor
       = uyumsuz.
    4. İlçe ve mahalle özeti, grup profilleri ve paneldeki bireysel form için model dosyası.

8 ilçede ihtiyaç sorusu yalnızca yardım alanlara sorulduğu için model 31 ilçede eğitilir; talep edip almayan
gruplar da bu 31 ilçede hesaplanır.

Çalıştırma:
    python 03_sosyal_yardim.py --veri data --cikti cikti/03_sosyal_yardim --panel panel
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (adjusted_rand_score, average_precision_score, confusion_matrix,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOHUM = 42
GRUPLAR = ["Acil", "Almalı", "Alsa iyi olur", "Gerekmiyor"]

# Veri okuma ve birleştirme 01_eda.py ile aynı (kod tekrarı olmasın diye oradan alınır)
_spec = importlib.util.spec_from_file_location("eda", Path(__file__).with_name("01_eda.py"))
eda = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eda)

# ---------------------------------------------------------------------------
# 1. ÖZELLİKLER (formda da sorulanlar)
# ---------------------------------------------------------------------------
SES_SIRA = {"E": 0, "D": 1, "C": 2, "C+": 3, "B": 4, "B+": 5, "A": 6, "A+": 7}
EGITIM = {"OKUMA-YAZMA BİLMİYOR": 0, "İLKOKUL": 1, "İLKÖĞRETİM / ORTAOKUL": 2, "LİSE": 3, "AÇIKÖĞRETİM": 4,
          "YÜKSEKOKUL": 4, "ÜNİVERSİTE": 4, "YÜKSEK LİSANS": 5, "DOKTORA": 5}
YAS = {"18-25": 1, "26-33": 2, "34-41": 3, "42-49": 4, "50-57": 5, "58-65": 6, "66+": 7}

# Girdiler: 02_kumeleme.py'deki göstergelerin HANE düzeyindeki karşılıkları + 3 temel hane bilgisi.
# özellik: (başlık, formdaki soru, yön)   yön: +1 = olasılığı düşüremez; -1 = olasılığı artıramaz; 0 = serbest
OZELLIKLER = {
    "hane_buyuklugu": ("Temel", "Hanede kaç kişi yaşıyor?", 0),
    "cocuk_sayisi": ("Temel", "Kaç çocuk (0-17 yaş) var?", 0),
    "kiraci": ("Temel", "Kirada mı oturuyor?", 1),
    "ses_d_e": ("Yoksulluk", "Mahallenin SES grubu D ya da E mi? (mahalleden alınır)", 1),
    "arac_yok": ("Yoksulluk", "Hanede otomobil yok mu?", 1),
    "komur": ("Yoksulluk", "Kömür/odun sobasıyla mı ısınıyor?", 1),
    "kronik": ("Sağlık", "Hanede kronik hasta var mı?", 1),
    "engelli": ("Sağlık", "Hanede engelli birey var mı?", 1),
    "yasli": ("Sağlık", "Hanede 66 yaş üstü biri var mı?", 0),
    "okuryazar_olmayan": ("Eğitim ve dijital erişim", "Okuma yazma bilmeyen yetişkin var mı?", 1),
    "en_fazla_ilkokul": ("Eğitim ve dijital erişim", "26 yaş üstü yetişkinlerin hepsi en fazla ilkokul mezunu mu?", 1),
    "neet": ("Eğitim ve dijital erişim", "18-25 yaşında ne okulda ne işte olan genç var mı?", 1),
    "internet_yok": ("Eğitim ve dijital erişim", "Evde internet yok mu?", 1),
    "ogrencili_cihaz_yok": ("Eğitim ve dijital erişim", "Öğrenci var ve evde bilgisayar/tablet yok mu?", 1),
    "issiz_sayisi": ("İstihdam", "Kaç kişi işsiz?", 1),
    "genc_issiz": ("İstihdam", "18-25 yaşında işsiz genç var mı?", 1),
    "kadin_calismiyor": ("İstihdam", "Çalışma yaşındaki kadınların hiçbiri çalışmıyor mu?", 1),
    "duzensiz_is": ("İstihdam", "Düzensiz işte ya da seyyar çalışan var mı?", 1),
    "calisan_yok": ("İstihdam", "Çalışma yaşında kimse çalışmıyor mu?", 1),
    "ev_riskli": ("Konut ve deprem güvenliği", "Evini depreme karşı riskli buluyor mu?", 1),
    "ev_riski_bilmiyor": ("Konut ve deprem güvenliği", "Evinin deprem riskini bilmiyor mu?", 0),
    "kisi_basi_20m2_alti": ("Konut ve deprem güvenliği", "Kişi başı 20 m²'nin altında mı?", 1),
    # Kümelemede olmayan ama haneyi anlatan ek bilgiler (Egemen, 21 Ara: model kümelemeyle aynı olmak zorunda değil)
    "kisi_basi_m2": ("Ek hane bilgisi", "Kişi başı kaç m²? (evin net m² / kişi sayısı)", -1),
    "calisan_sayisi": ("Ek hane bilgisi", "Hanede kaç kişi çalışıyor?", -1),
    "ikamet_yil": ("Ek hane bilgisi", "Bu evde kaç yıldır oturuyor?", 0),
    "gocle_gelen": ("Ek hane bilgisi", "Hane İstanbul'a başka bir yerden göçle mi geldi?", 0),
    "savas_gocu": ("Ek hane bilgisi", "Göç nedeni savaş mı?", 1),
    "yanitlayan_kadin": ("Cevap veren kişi", "Cevap veren kişi kadın mı?", 0),
    "yanitlayan_yas": ("Cevap veren kişi", "Cevap veren kişinin yaş aralığı", 0),
    "yanitlayan_egitim": ("Cevap veren kişi", "Cevap veren kişinin eğitimi", -1),
    "yanitlayan_bekar": ("Cevap veren kişi", "Cevap veren kişi bekâr mı?", 0),
}
SES_SIZ = [k for k in OZELLIKLER if k != "ses_d_e"]

# Bilerek modele alınmayanlar ve nedenleri (rapor için)
DISARIDA = [
    ("Sosyal yardım soruları (B19a, B19b)", "Modelin hedefi ve onun parçası; girdi olursa model cevabı kopyalar (sızıntı)"),
    ("İlçe ve mahalle kimliği", "Model kişiyi değil yeri öğrenir; ayrıca ilçeye göre değişen anketör etkisini öğrenebilir"),
    ("Müstakil ev", "Saha kodlaması: bazı ilçelerde hanelerin %97-100'ü 'müstakil' (ilçe kimliği gibi çalışır)"),
    ("D1-D4 modül soruları (asayiş, sağlığı kötü, spor, ekonomik durum algısı, e-Devlet, musluk suyu)",
     "Her hane yalnızca bir modüle cevap verdi; haneler %75 boş kalırdı"),
    ("Mahalle hizmet memnuniyeti (C3)", "Hanenin ihtiyacını değil mahallesini anlatıyor; anketör etkisine açık"),
    ("Atık ve geri dönüşüm", "Yardım verilecek bir başlık değil"),
    ("EDA'da elenen göstergeler (psikolojik rahatsızlık, Down/otizm vb.)", "Çok nadir"),
    ("Site, gecekondu, özel bakım", "Çok nadir ya da saha kodlamasına açık"),
]


def ozellik_tablosu(hane: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """Kişi dosyasından hane düzeyine taşınan göstergeler + B dosyasındaki hane göstergeleri."""
    cal = a.Acalisma_durumu
    calisiyor = cal.fillna("").str.startswith(eda.CALISAN_ON_EK)
    issiz = cal.isin(eda.ISSIZ)
    yas = a.Ayas_araligi
    calisma_yasi = yas.isin(eda.CALISMA_YASI)
    genc = yas == "18-25"
    kadin_cy = calisma_yasi & (a.Acinsiyet == "KADIN")
    yetiskin26 = ~yas.isin(["0-17", "18-25"]) & a.Aegitim_durumu.notna()
    k = pd.DataFrame({
        "haneID": a.haneID, "kisi": 1, "cocuk": yas == "0-17", "yasli": yas == "66+", "ogrenci": a.Aogrenci_mi == "EVET",
        "issiz": issiz, "genc_issiz": genc & issiz, "calisma_yasi": calisma_yasi, "calisan_cy": calisma_yasi & calisiyor,
        "kadin_cy": kadin_cy, "kadin_calisan": kadin_cy & calisiyor,
        "duzensiz": cal.isin(["İşçi / Hizmetli (Düzensiz, zaman zaman çalışan)", "Seyyar Satıcı"]),
        "okuryazar_degil": ~yas.eq("0-17") & (a.Aegitim_durumu == "OKUMA-YAZMA BİLMİYOR"),
        "yetiskin26": yetiskin26,
        "yetiskin26_ilkokul_ustu": yetiskin26 & ~a.Aegitim_durumu.isin(["OKUMA-YAZMA BİLMİYOR", "İLKOKUL"]),
        "neet": genc & ~calisiyor & (a.Aogrenci_mi == "HAYIR"), "calisan": calisiyor,
    }).groupby("haneID").sum()
    h = hane.join(k, on="haneID")
    sec = eda.secili
    cihaz = sec(h.B14e_laptop) | sec(h.B14e_tablet) | sec(h.B14e_m_pc)
    m2 = pd.to_numeric(h.B10netm2, errors="coerce").replace(0, np.nan)          # '0' = bilinmiyor
    risk = h.B11aev_risk
    f = lambda x: x.astype(float)
    F = pd.DataFrame({
        "hane_buyuklugu": h.kisi, "cocuk_sayisi": h.cocuk, "kiraci": f(h.BmulkB7 == "Kiracı"),
        "ses_d_e": f(h.BSES_skor.isin(["D", "E"])).where(h.BSES_skor.notna()),
        "arac_yok": f(h.B18amvm_arac == "Yok"), "komur": f(sec(h.B12i_komur)),
        "kronik": f(h.B1kronik_has == "EVET"), "engelli": f(h.B2engelli == "EVET"), "yasli": f(h.yasli > 0),
        "okuryazar_olmayan": f(h.okuryazar_degil > 0),
        "en_fazla_ilkokul": f((h.yetiskin26 > 0) & (h.yetiskin26_ilkokul_ustu == 0)),
        "neet": f(h.neet > 0), "internet_yok": f(~sec(h.B14e_int)), "ogrencili_cihaz_yok": f((h.ogrenci > 0) & ~cihaz),
        "issiz_sayisi": h.issiz, "genc_issiz": f(h.genc_issiz > 0),
        "kadin_calismiyor": f((h.kadin_cy > 0) & (h.kadin_calisan == 0)), "duzensiz_is": f(h.duzensiz > 0),
        "calisan_yok": f((h.calisma_yasi > 0) & (h.calisan_cy == 0)),
        "ev_riskli": f(risk == "Evet"), "ev_riski_bilmiyor": f(risk == "Bilmiyorum"),
        "kisi_basi_20m2_alti": f(m2 / h.kisi < 20).where(m2.notna()),
        "kisi_basi_m2": m2 / h.kisi, "calisan_sayisi": h.calisan,
        "ikamet_yil": pd.to_numeric(h.B0ikamet_yil, errors="coerce").replace(0, np.nan),   # '0' = bilinmiyor
        "gocle_gelen": f(h.C1cgsebep.notna() & h.C1cgsebep.astype(str).ne("0")),
        "savas_gocu": f(h.C1cgsebep == "Savaş (Memlekette)"),
        "yanitlayan_kadin": f(h.Bcinsiyet == "KADIN"), "yanitlayan_yas": h.Byas_araligi.map(YAS),
        "yanitlayan_egitim": h.Begitim_durumu.map(EGITIM), "yanitlayan_bekar": f(h.Bmedeni_durum == "BEKAR"),
    })
    return F[list(OZELLIKLER)]


# ---------------------------------------------------------------------------
# 2. MODELLER
# ---------------------------------------------------------------------------
def lightgbm_modeli(kolonlar):
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=TOHUM, verbose=-1,
                              monotone_constraints=[OZELLIKLER[c][2] for c in kolonlar])


def modeller(kolonlar):
    return {
        "LightGBM (yön kısıtlı)": lightgbm_modeli(kolonlar),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(400, min_samples_leaf=10, n_jobs=-1, random_state=TOHUM)),
        "MLP": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier((32, 16), alpha=1e-3, max_iter=400, early_stopping=True, random_state=TOHUM)),
    }


def capraz_dogrulama(X, y, surum):
    """5 katlı çapraz doğrulama: her hane, kendisini görmeyen bir modelle tahmin edilir."""
    skf = StratifiedKFold(5, shuffle=True, random_state=TOHUM)
    kol = list(X.columns)
    tahmin, sonuc = {}, []
    for ad in modeller(kol):
        p = np.zeros(len(y))
        for egit, test in skf.split(X, y):
            p[test] = modeller(kol)[ad].fit(X.iloc[egit], y.iloc[egit]).predict_proba(X.iloc[test])[:, 1]
        tahmin[ad] = p
        sonuc.append({"sürüm": surum, "model": ad, "girdi_sayısı": len(kol), "ROC_AUC": round(roc_auc_score(y, p), 3),
                      "PR_AUC": round(average_precision_score(y, p), 3), "taban_oran": round(y.mean(), 3)})
        print(f"  {ad:24s} ROC-AUC {sonuc[-1]['ROC_AUC']}  PR-AUC {sonuc[-1]['PR_AUC']}")
    return tahmin, pd.DataFrame(sonuc)


# ---------------------------------------------------------------------------
# 3. GRUPLAMA (tek boyutlu K-Means)
# ---------------------------------------------------------------------------
def grupla(p: np.ndarray):
    x = p.reshape(-1, 1)
    km = KMeans(4, n_init=20, random_state=TOHUM).fit(x)
    merkez = np.sort(km.cluster_centers_.ravel())[::-1]
    sinir = [(merkez[i] + merkez[i + 1]) / 2 for i in range(3)]           # Acil | Almalı | Alsa iyi olur | Gerekmiyor
    rng = np.random.default_rng(TOHUM)
    ornek = rng.choice(len(x), min(15000, len(x)), replace=False)
    sil = silhouette_score(x[ornek], km.labels_[ornek])
    ari = []
    for t in range(20):
        alt = rng.choice(len(x), int(0.8 * len(x)), replace=False)
        ari.append(adjusted_rand_score(km.labels_[alt], KMeans(4, n_init=5, random_state=t).fit(x[alt]).labels_))
    return sinir, sil, float(np.mean(ari))


def grup_adi(p, sinir):
    return np.select([p >= sinir[0], p >= sinir[1], p >= sinir[2]], GRUPLAR[:3], GRUPLAR[3])


# ---------------------------------------------------------------------------
# 4. PANEL İÇİN MODEL DOSYASI (tarayıcıda çalışan LightGBM)
# ---------------------------------------------------------------------------
def panel_modeli(model, kolonlar, sinir, mahalle_ses, yol: Path):
    """LightGBM ağaçlarını JSON'a döker; panel formu bu ağaçları tarayıcıda dolaşarak olasılığı hesaplar."""
    dump = model.booster_.dump_model()

    eksik_turu = {"None": 0, "Zero": 1, "NaN": 2}

    def sade(d):
        # yaprak: sayı; dal: [özellik sırası, eşik, eksikte sola mı, eksik türü (0 yok, 1 sıfır, 2 NaN), sol, sağ]
        if "leaf_value" in d:
            return round(d["leaf_value"], 7)
        assert d["decision_type"] == "<="
        return [d["split_feature"], d["threshold"], int(d["default_left"]), eksik_turu[d["missing_type"]],
                sade(d["left_child"]), sade(d["right_child"])]

    veri = {"ozellikler": kolonlar, "sorular": {k: OZELLIKLER[k][1] for k in kolonlar},
            "agaclar": [sade(t["tree_structure"]) for t in dump["tree_info"]], "sinirlar": sinir, "gruplar": GRUPLAR,
            "mahalle_ses": mahalle_ses}
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text("window.SY_MODEL = " + json.dumps(veri, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")


def nufus_agirligi(hane: pd.DataFrame, kisi: pd.Series, yol: Path) -> pd.DataFrame:
    """Anket hanesini İstanbul'a ölçekleyen ilçe ağırlığı.
    İlçedeki tahmini hane = TÜİK ADNKS 2021 ilçe nüfusu / ankette o ilçenin ortalama hane büyüklüğü;
    ağırlık = tahmini hane / ilçedeki anket hanesi (aynı ilçedeki her hane aynı ağırlığı alır)."""
    nufus = pd.read_csv(yol).set_index("ilce").nufus_2021
    g = pd.DataFrame({"ilce": hane.ilce, "kisi": kisi}).groupby("ilce").agg(anket_hane=("kisi", "size"),
                                                                           ort_hane=("kisi", "mean"))
    assert set(g.index) <= set(nufus.index), set(g.index) - set(nufus.index)
    g["nufus_2021"] = nufus.reindex(g.index)
    g["tahmini_hane"] = g.nufus_2021 / g.ort_hane
    g["agirlik"] = g.tahmini_hane / g.anket_hane
    return g


def panel_ozeti(T, A, agirlik, uygun_ilce, yol: Path):
    """İlçe bazında talep edip almayanların gruplara dağılımı: anket hanesi, tahmini İstanbul hanesi ve kişisi."""
    def say(d):
        c = d.grup.value_counts()
        return [int(c.get(g, 0)) for g in GRUPLAR]

    def olcekli(d, i, kol=None):
        w = agirlik.agirlik[i]
        if kol is None:
            return [int(round(d[d.grup == g].shape[0] * w)) for g in GRUPLAR]
        return [int(round(d.loc[d.grup == g, kol].sum() * w)) for g in GRUPLAR]
    ilce = {i: {"talep": say(g), "hane": olcekli(g, i), "kisi": olcekli(g, i, "kisi"),
                "alan": int((A.ilce == i).sum()), "uyumsuz": int(A[(A.ilce == i)].uyumsuz.sum()),
                "alan_hane": int(round((A.ilce == i).sum() * agirlik.agirlik[i])),
                "uyumsuz_hane": int(round(A[(A.ilce == i)].uyumsuz.sum() * agirlik.agirlik[i]))}
            for i, g in T.groupby("ilce")}
    mahalle = {int(m): say(g) for m, g in T.groupby("mahalle_id")}
    veri = {"gruplar": GRUPLAR, "ilce": ilce, "mahalle": mahalle, "uygun_ilceler": sorted(uygun_ilce),
            "kaynak": "TÜİK ADNKS 2021 ilçe nüfusu"}
    yol.write_text("window.SY_OZET = " + json.dumps(veri, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. GRAFİKLER
# ---------------------------------------------------------------------------
def grafik_roc(y, tahmin, yol):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for ad, p in tahmin.items():
        f, t, _ = roc_curve(y, p)
        ax.plot(f, t, label=f"{ad} ({roc_auc_score(y, p):.2f})")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title("Yardım alma modeli: ROC eğrisi")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def grafik_gruplar(T, sinir, yol):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(T.p_alma, bins=60, color="#2e6f8e")
    for s in sinir:
        ax.axvline(s, color="#e3120b", lw=1.5)
    ust = [1] + sinir + [0]
    for i, g in enumerate(GRUPLAR):
        ax.text((ust[i] + ust[i + 1]) / 2, ax.get_ylim()[1] * 0.92, g, ha="center", fontsize=9)
    ax.set_xlabel("Yardım alanlara benzerlik (modelin olasılığı)")
    ax.set_ylabel("Hane sayısı")
    ax.set_title("Yardıma ihtiyacı var deyip almayan haneler")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. ANA AKIŞ
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="data")
    p.add_argument("--cikti", default="cikti/03_sosyal_yardim")
    p.add_argument("--panel", default="panel")
    p.add_argument("--nufus", default="kaynak/adnks_2021_ilce_nufus.csv")
    args = p.parse_args()
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    t = eda.oku(Path(args.veri), Path(args.veri) / "_onbellek")
    hane = eda.birlestir(t)
    F = ozellik_tablosu(hane, t["boluma"])

    alir = hane.B19asosyard.map({"Evet": 1, "Hayır": 0})
    ihtiyac = (hane.B19bsosyar_iyok != "Yardıma ihtiyaç yok").astype(int)
    tutarli = ~hane.ilce.isin(eda.SY_TUTARSIZ_ILCELER)

    # 1) Politikayı öğren (31 ilçe)
    egit = tutarli & alir.notna()
    y = alir[egit].astype(int).reset_index(drop=True)
    print(f"Eğitim: {len(y)} hane, yardım alan %{y.mean()*100:.1f}")
    SURUMLER = {"SES'li": list(OZELLIKLER), "SES'siz": SES_SIZ}
    tahminler, tablolar = {}, []
    for surum, kol in SURUMLER.items():
        tahmin, tablo = capraz_dogrulama(F.loc[egit, kol].reset_index(drop=True), y, surum)
        tahminler.update({(surum, m): p for m, p in tahmin.items()})
        tablolar.append(tablo)
    karsilastirma = pd.concat(tablolar).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    # Gruplama ve panel formu için: en yüksek ROC-AUC'lu LightGBM sürümü (form tarayıcıda LightGBM ağaçlarıyla çalışır)
    # SES'li sürüm seçildi
    surum, secilen = "SES'li", "LightGBM (yön kısıtlı)"
    kolonlar = SURUMLER[surum]
    X = F.loc[egit, kolonlar].reset_index(drop=True)
    model = lightgbm_modeli(kolonlar).fit(X, y)
    p_alma = pd.Series(model.predict_proba(F[kolonlar])[:, 1], index=hane.index)
    p_alma[egit] = tahminler[(surum, secilen)]          # eğitim hanelerinde kendini görmeyen tahmin
    tahmin = {f"{m} – {s_}": p for (s_, m), p in tahminler.items()}
    print(f"Gruplama için kullanılan: {secilen}, {surum}")

    # 2-3) Talep edip almayanlar ve gruplar
    D = hane[["haneID", "ilce", "mahalle_id", "mahalle"]].assign(p_alma=p_alma, alir=alir, ihtiyac=ihtiyac,
                                                                kisi=F.hane_buyuklugu)
    agirlik = nufus_agirligi(hane, F.hane_buyuklugu, Path(args.nufus))
    T = D[tutarli & (D.ihtiyac == 1) & (D.alir == 0)].copy()
    A = D[tutarli & (D.alir == 1)].copy()
    sinir, sil, ari = grupla(T.p_alma.values)
    T["grup"] = grup_adi(T.p_alma.values, sinir)
    A["grup"] = grup_adi(A.p_alma.values, sinir)
    A["uyumsuz"] = ((A.grup == "Gerekmiyor") & (A.ihtiyac == 0)).astype(int)
    print(f"Talep edip almayan: {len(T)} hane; silhouette {sil:.2f}, kararlılık {ari:.2f}; "
          f"sınırlar {[round(s, 3) for s in sinir]}")
    print(T.grup.value_counts().reindex(GRUPLAR).to_string())

    # Eşik 0.5'te karışıklık matrisi (rapor için)
    cm = confusion_matrix(y, (tahminler[(surum, secilen)] >= 0.5).astype(int))

    # Grup profilleri: her grubun ortalama özellikleri
    profil = F.loc[T.index, kolonlar].assign(grup=T.grup).groupby("grup").mean().reindex(GRUPLAR).round(2)
    profil.insert(0, "hane", T.grup.value_counts().reindex(GRUPLAR).values)
    profil.insert(1, "benzerlik_ort_%", (T.groupby("grup").p_alma.mean().reindex(GRUPLAR) * 100).round(1).values)
    alan_profil = F.loc[A.index, kolonlar].mean().round(2).rename("yardım_alanlar")

    # İlçe tablosu
    ilce = T.groupby("ilce").grup.value_counts().unstack(fill_value=0).reindex(columns=GRUPLAR, fill_value=0)
    ilce["talep_edip_almayan"] = ilce.sum(axis=1)
    ilce["Acil+Almalı_%"] = ((ilce.Acil + ilce.Almalı) / ilce.talep_edip_almayan * 100).round(1)
    ilce["yardım_alan"] = A.groupby("ilce").size()
    ilce["uyumsuz_alan_%"] = (A.groupby("ilce").uyumsuz.mean() * 100).round(1)
    w = agirlik.agirlik.reindex(ilce.index)
    for g in GRUPLAR:
        ilce[f"{g}_tahmini_hane"] = (ilce[g] * w).round().astype(int)
        ilce[f"{g}_tahmini_kisi"] = (T[T.grup == g].groupby("ilce").kisi.sum().reindex(ilce.index, fill_value=0) * w).round().astype(int)
    ilce = ilce.sort_values("Acil+Almalı_%", ascending=False)
    olcek_toplam = {g: int(ilce[f"{g}_tahmini_hane"].sum()) for g in GRUPLAR}
    print("Tahmini İstanbul hanesi (31 ilçe):", olcek_toplam,
          "kişi:", {g: int(ilce[f"{g}_tahmini_kisi"].sum()) for g in GRUPLAR})

    # Kaydet
    onem = pd.Series(model.booster_.feature_importance("gain"), index=kolonlar).reindex(list(OZELLIKLER))
    onem = (onem / onem.sum() * 100).round(1).sort_values(ascending=False).rename("önem_%")
    with pd.ExcelWriter(cikti / "sosyal_yardim_sonuclari.xlsx") as w:
        pd.DataFrame({"adım": ["1 Politikayı öğren", "2 Talep edenlere uygula", "3 Grupla", "Uyumsuzluk"],
                      "açıklama": [f"Yardım alan haneler (31 ilçe, {len(y)} hane) üzerinde RF, LightGBM, MLP; SES'li ve SES'siz; "
                                   f"5 katlı çapraz doğrulama. Gruplamada kullanılan: {secilen}, {surum}.",
                                   f"İhtiyacı olduğunu söyleyip yardım almayan {len(T)} haneye modelin olasılığı = yardım alanlara benzerlik.",
                                   f"Benzerlik üzerinde K-Means k=4. Silhouette {sil:.2f}, kararlılık (ARI, %80 alt örneklem) {ari:.2f}. "
                                   "Sınırlar: " + " / ".join(f"%{s*100:.1f}" for s in sinir),
                                   "Yardım alıyor, benzerliği 'Gerekmiyor' aralığında VE 'ihtiyacım yok' diyor."]}
                     ).to_excel(w, sheet_name="Yontem", index=False)
        karsilastirma.to_excel(w, sheet_name="Model_karsilastirma", index=False)
        pd.DataFrame(cm, index=["gerçek: almıyor", "gerçek: alıyor"],
                     columns=["tahmin: almıyor", "tahmin: alıyor"]).to_excel(w, sheet_name="Karisiklik_matrisi_0.5")
        pd.DataFrame([{"başlık": v[0], "girdi": k, "soru": v[1],
                       "yön_kısıtı": {1: "olasılığı düşüremez", -1: "olasılığı artıramaz", 0: "serbest"}[v[2]], "önem_%": onem[k]}
                      for k, v in OZELLIKLER.items()]
                     ).sort_values("önem_%", ascending=False).to_excel(w, sheet_name="Girdiler", index=False)
        pd.DataFrame(DISARIDA, columns=["alınmayan", "neden"]).to_excel(w, sheet_name="Alinmayanlar", index=False)
        profil.T.join(alan_profil).to_excel(w, sheet_name="Grup_profilleri")
        ilce.to_excel(w, sheet_name="Ilce")
        agirlik.round(3).to_excel(w, sheet_name="Nufus_agirligi")
        T[["haneID", "ilce", "mahalle", "p_alma", "grup"]].to_excel(w, sheet_name="Talep_edip_almayanlar", index=False)
    pd.DataFrame({"grup": GRUPLAR[:3], "alt_sinir": sinir}).to_csv(cikti / "grup_sinirlari.csv", index=False)

    grafik_roc(y, tahmin, cikti / "01_roc.png")
    grafik_gruplar(T, sinir, cikti / "02_gruplar.png")

    mahalle_ses = hane.dropna(subset=["BSES_skor"]).groupby("mahalle_id").BSES_skor.agg(
        lambda s: int(s.mode().iloc[0] in ("D", "E")))
    panel = Path(args.panel)
    panel_modeli(model, kolonlar, sinir, {int(k): int(v) for k, v in mahalle_ses.items()}, panel / "sy_model.js")
    # Panel formunun doğrulaması için örnek haneler (tarayıcıdaki hesap = Python'daki hesap)
    ornek = F[kolonlar].sample(200, random_state=TOHUM)
    (cikti / "form_kontrol.json").write_text(json.dumps(
        {"x": ornek.astype(object).where(ornek.notna(), None).values.tolist(),
         "p": model.predict_proba(ornek)[:, 1].tolist()}), encoding="utf-8")
    panel_ozeti(T, A, agirlik, set(hane.ilce[tutarli]), panel / "sy_ozet.js")
    print(karsilastirma.to_string())
    print(ilce.head(10).to_string())
    print("Çıktılar:", cikti.resolve())


if __name__ == "__main__":
    main()
