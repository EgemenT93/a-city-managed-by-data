"""
02_kumeleme.py  |  Başlık bazında mahalle kümeleme (K-Means)
===========================================================

Girdi : cikti/01_eda/mahalle_gostergeleri.csv ve gostergeler.csv (01_eda.py çıktıları)
Çıktı : cikti/02_kumeleme/

Her SDG başlığı AYRI kümelenir; her başlık yalnızca kendi göstergelerini kullanır.
    1. Göstergeler standartlaştırılır (her gösterge ortalama 0, standart sapma 1).
    2. K-Means, verisi yeterli mahallelerle eğitilir (en az 15 hane; D modülü başlıklarında
       en az 10 cevap). k = 2..6 için silhouette ve kararlılık hesaplanır.
    3. Seçilen k ile kümeler ihtiyaç düzeyine göre sıralanır (Düşük / Orta / Yüksek ihtiyaç).
    4. 858 mahallenin TAMAMI en yakın küme merkezine atanır. Az verili mahallelerin kararına
       "az veriyle" uyarısı eklenir. Hiç cevabı olmayan mahalle "veri yok" olur.
    5. İlçe kararı: ilçenin gösterge oranları (mahalle oranlarının hane ağırlıklı ortalaması) aynı ölçekle
       standartlaştırılır ve en yakın küme merkezine atanır.

Çalıştırma:
    python 02_kumeleme.py --eda cikti/01_eda --cikti cikti/02_kumeleme
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

# ---------------------------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------------------------
K_ADAYLARI = range(2, 7)
K_SECILEN = 3                 # her başlıkta 3 düzey: okunması kolay, kararlılığı yüksek
DUZEYLER = ["Düşük ihtiyaç", "Orta ihtiyaç", "Yüksek ihtiyaç"]
MIN_HANE = 15                 # eğitim için en az hane
MIN_MODUL_CEVAP = 10          # D modülü başlıklarında eğitim için en az cevap
TOHUM = 42
KARARLILIK_TEKRAR = 20        # her kararlılık testinde tekrar sayısı
EKSIK_PAYI = 0.10             # eksik veri testinde silinen gösterge değerlerinin payı

# Başlığın verisi hangi kaynaktan geliyor (az veri uyarısı için)
MODUL_KOLONU = {
    "Asayiş ve güvenlik": "cevap_D3",
}
SY_TUTARSIZ_ILCELER = ["ARNAVUTKÖY", "AVCILAR", "BAHÇELİEVLER", "BAĞCILAR",
                       "BÜYÜKÇEKMECE", "KÜÇÜKÇEKMECE", "SİLİVRİ", "ÇATALCA"]


# ---------------------------------------------------------------------------
# YARDIMCI FONKSİYONLAR
# ---------------------------------------------------------------------------
def egitim_maskesi(M: pd.DataFrame, baslik: str, kolonlar: list) -> pd.Series:
    """K-Means'in eğitileceği mahalleler: yeterli hane / cevap ve eksiksiz göstergeler."""
    maske = (M.hane_sayisi >= MIN_HANE) & M[kolonlar].notna().all(axis=1)
    if baslik in MODUL_KOLONU:
        maske &= M[MODUL_KOLONU[baslik]] >= MIN_MODUL_CEVAP
    return maske


def kararlilik(X: np.ndarray, k: int) -> float:
    """%80 alt örneklemlerle yeniden kümeleyip tam veriyle uyumu ölçer (ortalama ARI)."""
    rng = np.random.default_rng(TOHUM)
    tam = KMeans(k, n_init=10, random_state=TOHUM).fit(X)
    skorlar = []
    for _ in range(KARARLILIK_TEKRAR):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        alt = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(X[idx])
        skorlar.append(adjusted_rand_score(tam.labels_[idx], alt.labels_))
    return float(np.mean(skorlar))


def yakin_merkez_dizi(X: np.ndarray, merkezler: np.ndarray) -> np.ndarray:
    """Her satırı, yalnızca dolu (NaN olmayan) göstergelere bakarak en yakın merkeze atar. Hepsi boşsa -1."""
    fark = (X[:, None, :] - merkezler[None, :, :]) ** 2          # satır x merkez x gösterge
    uzaklik = np.nansum(fark, axis=2)
    sonuc = uzaklik.argmin(axis=1)
    sonuc[np.isnan(X).all(axis=1)] = -1
    return sonuc


def en_yakin_merkez(Z: pd.DataFrame, merkezler: np.ndarray) -> pd.Series:
    """Eksik göstergesi olan mahalleleri de, yalnızca dolu göstergelere bakarak en yakın merkeze atar."""
    a = yakin_merkez_dizi(Z.values.astype(float), merkezler).astype(float)
    a[a < 0] = np.nan
    return pd.Series(a, index=Z.index)


def kararlilik_baslangic(X: np.ndarray, k: int, n_init: int) -> float:
    """Farklı rastgele başlangıç merkezleriyle kurulan kümelerin ana çözümle uyumu (ortalama ARI).
    n_init=10: kullanılan yöntem (10 başlangıçtan en iyisi). n_init=1: tek başlangıç (daha sert test)."""
    ana = KMeans(k, n_init=10, random_state=TOHUM).fit(X).labels_
    return float(np.mean([adjusted_rand_score(ana, KMeans(k, n_init=n_init, random_state=TOHUM + 1 + t).fit(X).labels_)
                          for t in range(KARARLILIK_TEKRAR)]))


def kararlilik_eksik(X: np.ndarray, merkezler: np.ndarray) -> float:
    """Gösterge değerlerinin %10'u rastgele silinince mahallelerin yüzde kaçı aynı kümede kalıyor."""
    rng = np.random.default_rng(TOHUM)
    ana = yakin_merkez_dizi(X, merkezler)
    uyum = []
    for _ in range(KARARLILIK_TEKRAR):
        Xe = X.copy()
        Xe[rng.random(X.shape) < EKSIK_PAYI] = np.nan
        yeni = yakin_merkez_dizi(Xe, merkezler)
        gecerli = yeni >= 0
        uyum.append((yeni[gecerli] == ana[gecerli]).mean())
    return float(np.mean(uyum))


# ---------------------------------------------------------------------------
# BİR BAŞLIĞI KÜMELE
# ---------------------------------------------------------------------------
def baslik_kumele(M: pd.DataFrame, baslik: str, kolonlar: list, aciklama: dict) -> dict:
    egit = egitim_maskesi(M, baslik, kolonlar)
    ort, ss = M.loc[egit, kolonlar].mean(), M.loc[egit, kolonlar].std()
    Z = (M[kolonlar] - ort) / ss                      # tüm mahalleler, eğitim ölçeğiyle
    X = Z.loc[egit].values

    # k seçimi tablosu
    k_tablo = []
    for k in K_ADAYLARI:
        km = KMeans(k, n_init=10, random_state=TOHUM).fit(X)
        k_tablo.append({"başlık": baslik, "k": k,
                        "silhouette": round(silhouette_score(X, km.labels_), 3),
                        "kararlılık_ARI": round(kararlilik(X, k), 3)})

    km = KMeans(K_SECILEN, n_init=10, random_state=TOHUM).fit(X)
    # Kümeleri ihtiyaç düzeyine göre sırala: merkezin göstergelerde İstanbul (eğitim mahalleleri) ortalamasından
    # ortalama kaç yüzde puanı yukarıda olduğu. Puan cinsinden sapma, nadir göstergelerin (ör. kömür) z ölçeğinde
    # büyümesini önler; tüm göstergeler ihtiyaç yönlüdür (yüksek değer = daha çok ihtiyaç).
    sapma_puan = (km.cluster_centers_ * ss.values).mean(axis=1) * 100
    sira = np.argsort(sapma_puan)
    merkezler = km.cluster_centers_[sira]

    # Küme adı: merkezi İstanbul ortalamasının belirgin üstünde (z > 0.5) olan en fazla 2 gösterge.
    # Düzey sırası ortalama ihtiyaca göre; ad ise kümenin neden o düzeyde olduğunu söyler.
    adlar = []
    for i, merkez in enumerate(merkezler):
        one_cikan = [kolonlar[j] for j in np.argsort(-merkez) if merkez[j] > 0.5][:2]
        if i == 0:
            adlar.append("Göstergeler genel olarak İstanbul ortalamasının altında")
        elif not one_cikan:
            adlar.append("Göstergeler İstanbul ortalaması civarında")
        else:
            adlar.append("Öne çıkan: " + "; ".join(aciklama[g] for g in one_cikan))

    atama = en_yakin_merkez(Z, merkezler)
    profil_adi = atama.map(lambda v: adlar[int(v)] if pd.notna(v) else "")
    karar = atama.map(lambda v: DUZEYLER[int(v)] if pd.notna(v) else "Veri yok")
    duzey_no = atama + 1                               # 1 = düşük, 3 = yüksek

    # Uyarılar
    uyari = pd.Series("", index=M.index)
    az = M.hane_sayisi < MIN_HANE
    if baslik in MODUL_KOLONU:
        az |= M[MODUL_KOLONU[baslik]] < MIN_MODUL_CEVAP
    eksik_gosterge = M[kolonlar].isna().any(axis=1) & M[kolonlar].notna().any(axis=1)
    uyari[az | eksik_gosterge] = "Az veriyle"
    if baslik == "Sosyal yardım":
        tutarsiz = M.ilce.isin(SY_TUTARSIZ_ILCELER)
        uyari[tutarsiz] = "Bu ilçede ihtiyaç sorusu tutarsız: yalnızca yardım alma oranıyla"
    uyari[karar == "Veri yok"] = ""

    # Küme profilleri (eğitim mahallelerinde ortalama oranlar, %)
    profil = M.loc[egit, kolonlar].groupby(karar[egit]).mean().mul(100).round(1).reindex(DUZEYLER)
    profil.insert(0, "mahalle_sayısı", karar[egit].value_counts().reindex(DUZEYLER).values)
    profil.insert(0, "küme_adı", adlar)
    profil.insert(0, "başlık", baslik)

    sil = silhouette_score(X, np.argsort(sira)[km.labels_])
    kar_baslangic = kararlilik_baslangic(X, K_SECILEN, n_init=10)
    kar_tek = kararlilik_baslangic(X, K_SECILEN, n_init=1)
    kar_eksik = kararlilik_eksik(X, merkezler)
    return {"ort": ort, "ss": ss, "merkezler": merkezler, "adlar": adlar,
            "sapma_puan": np.round(sapma_puan[sira], 1), "k_tablo": k_tablo, "karar": karar, "profil_adi": profil_adi, "duzey_no": duzey_no, "uyari": uyari,
            "profil": profil, "egitim_sayisi": int(egit.sum()), "silhouette": sil,
            "kar_baslangic": kar_baslangic, "kar_tek": kar_tek, "kar_eksik": kar_eksik}


# ---------------------------------------------------------------------------
# İLÇE ÖZETİ
# ---------------------------------------------------------------------------
def ilce_oranlari(M: pd.DataFrame, kolonlar: list) -> pd.DataFrame:
    """İlçenin gösterge oranları: mahalle oranlarının hane sayısıyla ağırlıklı ortalaması (ilçeyi tek büyük mahalle sayar)."""
    def ort(grup, g):
        dolu = grup[g].notna()
        return np.average(grup.loc[dolu, g], weights=grup.hane_sayisi[dolu]) if dolu.any() else np.nan
    return pd.DataFrame({g: M.groupby("ilce").apply(lambda grp: ort(grp, g)) for g in kolonlar})


def ilce_ozeti(M: pd.DataFrame, duzey: pd.DataFrame, modeller: dict, kolon_haritasi: dict) -> pd.DataFrame:
    """İlçe kararı: ilçenin kendi gösterge oranları mahallelerle aynı ölçekle standartlaştırılır ve
    mahalle kümelemesinin en yakın merkezine atanır. Mahalle dağılımı ayrıca raporlanır."""
    satirlar = {i: {"ilce": i, "mahalle_sayısı": int(n)} for i, n in M.groupby("ilce").size().items()}
    for b in duzey.columns:
        s, kol = modeller[b], kolon_haritasi[b]
        O = ilce_oranlari(M, kol)
        atama = en_yakin_merkez((O - s["ort"]) / s["ss"], s["merkezler"])
        for i in O.index:
            d = duzey.loc[M.ilce == i, b]
            satirlar[i][b] = DUZEYLER[int(atama[i])] if pd.notna(atama[i]) else "Veri yok"
            satirlar[i][b + "_küme_adı"] = s["adlar"][int(atama[i])] if pd.notna(atama[i]) else ""
            for no, ad in zip([1, 2, 3], ["düşük", "orta", "yüksek"]):
                satirlar[i][f"{b}_{ad}_mahalle"] = int((d == no).sum())
    return pd.DataFrame(list(satirlar.values()))


# ---------------------------------------------------------------------------
# GRAFİKLER
# ---------------------------------------------------------------------------
def grafik_k(k_tablo: pd.DataFrame, yol: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for b, g in k_tablo.groupby("başlık", sort=False):
        axes[0].plot(g.k, g.silhouette, marker="o", label=b)
        axes[1].plot(g.k, g.kararlılık_ARI, marker="o", label=b)
    axes[0].set_title("Silhouette (yüksek = kümeler daha ayrık)")
    axes[1].set_title("Kararlılık (yüksek = alt örneklemde aynı kümeler)")
    for ax in axes:
        ax.axvline(K_SECILEN, color="grey", ls="--", lw=1)
        ax.set_xlabel("k (küme sayısı)")
        ax.set_xticks(list(K_ADAYLARI))
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=7, frameon=False, bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def grafik_ilce(ilce: pd.DataFrame, basliklar: list, yol: Path):
    P = ilce.set_index("ilce")[basliklar].apply(lambda c: c.map({d: i + 1 for i, d in enumerate(DUZEYLER)}))
    P = P.loc[P.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, 11))
    im = ax.imshow(P.values, cmap="YlOrRd", vmin=1, vmax=3, aspect="auto")
    ax.set_xticks(range(len(basliklar)), basliklar, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(P)), P.index, fontsize=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.5, ticks=[1, 2, 3])
    cb.ax.set_yticklabels(DUZEYLER, fontsize=8)
    ax.set_title("İlçe kararları (ilçe oranları en yakın küme merkezine)")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


UYARI_KODU = {"": 0, "Az veriyle": 1, "Bu ilçede ihtiyaç sorusu tutarsız: yalnızca yardım alma oranıyla": 2}


# ---------------------------------------------------------------------------
# PANEL VERİSİ (panel/veri.js)
# ---------------------------------------------------------------------------
def panel_verisi(M, G, karar, adi, uyari, ilce, basliklar, ozet, yol: Path):
    """Panelin okuduğu veri dosyası. Oranlar % olarak, tek ondalık."""
    gosterge = {b: [{"id": g, "ad": a, "ist": round(i, 1)} for g, a, i in
                    G[G.başlık == b][["gösterge", "açıklama", "İstanbul_%"]].itertuples(index=False)]
                for b in basliklar}
    kolonlar = G.gösterge.tolist()
    mahalleler = []
    for mid, r in M.iterrows():
        mahalleler.append({
            "id": int(mid), "ilce": r.ilce, "ad": r.mahalle, "hane": int(r.hane_sayisi),
            "k": [DUZEYLER.index(karar.at[mid, b]) + 1 if karar.at[mid, b] in DUZEYLER else 0 for b in basliklar],
            "u": [UYARI_KODU.get(uyari.at[mid, b], 0) for b in basliklar],
            "o": [None if pd.isna(r[g]) else round(r[g] * 100, 1) for g in kolonlar],
        })
    ilceler = []
    for _, r in ilce.iterrows():
        grup = M[M.ilce == r.ilce]
        oran = [None if grup[g].notna().sum() == 0 else
                round(float(np.average(grup[g].dropna(), weights=grup.hane_sayisi[grup[g].notna()])) * 100, 1)
                for g in kolonlar]
        ilceler.append({"ad": r.ilce,
                        "k": [DUZEYLER.index(r[b]) + 1 if r[b] in DUZEYLER else 0 for b in basliklar], "o": oran})
    # Küme adları başlık başına düzey sırasıyla (mahallede düzey numarasından bulunur)
    kume_adlari = {b: [adi.loc[karar[b] == d, b].iloc[0] if (karar[b] == d).any() else "" for d in DUZEYLER]
                   for b in basliklar}
    oz = ozet.set_index("başlık")
    veri = {"basliklar": [{"ad": b, "sdg": G[G.başlık == b].SDG.iloc[0], "g": gosterge[b], "kume": kume_adlari[b],
                           "sil": float(oz.at[b, "silhouette_k3"]), "kar": float(oz.at[b, "kararlılık_ARI"]),
                           "kb": float(oz.at[b, "kararlılık_başlangıç_ARI"]), "ke": float(oz.at[b, "kararlılık_eksik_veri_uyum"])}
                          for b in basliklar],
            "uyarilar": ["", "Az veriyle", "Bu ilçede ihtiyaç sorusu tutarsız: yalnızca yardım alma oranıyla"],
            "kolonlar": kolonlar, "duzeyler": DUZEYLER, "mahalleler": mahalleler, "ilceler": ilceler}
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text("window.VERI = " + json.dumps(veri, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")


# ---------------------------------------------------------------------------
# ANA AKIŞ
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eda", default="cikti/01_eda")
    p.add_argument("--cikti", default="cikti/02_kumeleme")
    p.add_argument("--panel", default="panel/veri.js", help="panelin okuduğu veri dosyası")
    args = p.parse_args()
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    M = pd.read_csv(Path(args.eda) / "mahalle_gostergeleri.csv", index_col="mahalle_id")
    G = pd.read_csv(Path(args.eda) / "gostergeler.csv")
    G = G[G.durum == "seçildi"]
    basliklar = list(dict.fromkeys(G.başlık))
    aciklama = dict(zip(G.gösterge, G.açıklama))

    k_tablo, profiller, ozet = [], [], []
    karar = pd.DataFrame(index=M.index)
    duzey = pd.DataFrame(index=M.index)
    uyari = pd.DataFrame(index=M.index)
    adi = pd.DataFrame(index=M.index)
    modeller, kolon_haritasi = {}, {}
    for b in basliklar:
        kolonlar = G[G.başlık == b].gösterge.tolist()
        s = baslik_kumele(M, b, kolonlar, aciklama)
        modeller[b], kolon_haritasi[b] = s, kolonlar
        k_tablo += s["k_tablo"]
        profiller.append(s["profil"])
        karar[b], duzey[b], uyari[b], adi[b] = s["karar"], s["duzey_no"], s["uyari"], s["profil_adi"]
        dagilim = s["karar"].value_counts()
        ozet.append({"başlık": b, "SDG": G[G.başlık == b].SDG.iloc[0], "gösterge_sayısı": len(kolonlar),
                     "eğitim_mahalle": s["egitim_sayisi"], "silhouette_k3": round(s["silhouette"], 3),
                     "kararlılık_başlangıç_ARI": round(s["kar_baslangic"], 3),
                     "kararlılık_tek_başlangıç_ARI": round(s["kar_tek"], 3),
                     "kararlılık_eksik_veri_uyum": round(s["kar_eksik"], 3),
                     **{d: int(dagilim.get(d, 0)) for d in DUZEYLER + ["Veri yok"]},
                     "az_veriyle_uyarı": int((s["uyari"] != "").sum()),
                     "İstanbul'dan_sapma_puan (düşük/orta/yüksek)": " / ".join(f"{v:+.1f}" for v in s["sapma_puan"])})
        print(f"{b:28s} sil={s['silhouette']:.2f}  " + "  ".join(f"{d}:{dagilim.get(d, 0)}" for d in DUZEYLER))

    k_tablo = pd.DataFrame(k_tablo)
    ozet = pd.DataFrame(ozet).merge(k_tablo[k_tablo.k == K_SECILEN][["başlık", "kararlılık_ARI"]], on="başlık")
    ilce = ilce_ozeti(M, duzey, modeller, kolon_haritasi)

    # Mahalle kararları: uzun tablo (panel ve rapor için)
    uzun = []
    for b in basliklar:
        kol = G[G.başlık == b].gösterge.tolist()
        for mid in M.index:
            uzun.append({"mahalle_id": mid, "ilce": M.at[mid, "ilce"], "mahalle": M.at[mid, "mahalle"],
                         "hane_sayisi": M.at[mid, "hane_sayisi"], "başlık": b,
                         "karar": karar.at[mid, b], "küme_adı": adi.at[mid, b], "uyarı": uyari.at[mid, b]})
    uzun = pd.DataFrame(uzun)
    genis = M[["ilce", "mahalle", "hane_sayisi"]].join(karar)

    with pd.ExcelWriter(cikti / "kumeleme_sonuclari.xlsx") as w:
        pd.DataFrame({"sayfa": ["Ozet", "k_secimi", "Kume_profilleri", "Mahalle_kararlari", "Ilce_kararlari"],
                      "açıklama": ["Başlık başına küme dağılımı, silhouette ve üç kararlılık testi (k=3): farklı başlangıç merkezleri (ARI), "
                                   "%80 alt örneklem (kararlılık_ARI), gösterge değerlerinin %10'u silinince aynı kümede kalan mahalle payı",
                                   "k=2..6 için silhouette ve kararlılık",
                                   "Her düzeyde göstergelerin ortalama oranı (%)",
                                   "858 mahallenin her başlıktaki kararı",
                                   "İlçe kararları: ilçenin gösterge oranları en yakın küme merkezine atanır; düzeylere göre mahalle sayıları"]}
                     ).to_excel(w, sheet_name="Icindekiler", index=False)
        ozet.to_excel(w, sheet_name="Ozet", index=False)
        k_tablo.to_excel(w, sheet_name="k_secimi", index=False)
        pd.concat(profiller).to_excel(w, sheet_name="Kume_profilleri")
        genis.to_excel(w, sheet_name="Mahalle_kararlari")
        ilce.to_excel(w, sheet_name="Ilce_kararlari", index=False)
    uzun.to_csv(cikti / "mahalle_kararlari.csv", index=False)
    ilce.to_csv(cikti / "ilce_kararlari.csv", index=False)
    grafik_k(k_tablo, cikti / "01_k_secimi.png")
    grafik_ilce(ilce, basliklar, cikti / "02_ilce_kararlari.png")
    panel_verisi(M, G, karar, adi, uyari, ilce, basliklar, ozet, Path(args.panel))
    print(ozet.to_string())
    print("Çıktılar:", cikti.resolve())


if __name__ == "__main__":
    main()
