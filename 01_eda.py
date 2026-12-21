"""
01_eda.py  |  Keşifçi Veri Analizi (EDA)
=========================================

Projenin üç script'inden ilki:
    01_eda.py         -> kolonları SDG başlıklarına ayırır, göstergeleri seçer (bu dosya)
    02_kumeleme.py    -> seçilen göstergelerle mahalle kümeleri
    03_sosyal_yardim.py -> sosyal yardım modeli

Veri: İBB "Veriye Dayalı Yönetim Modeli" hane anketi (2021-22)
      boluma.xlsx (kişi), bolumb.xlsx (hane), bolumc.xlsx (hane), bolumd1-4.xlsx (dönüşümlü modüller)

Bu script şunları yapar:
    1. Dosyaları okur ve haneID ile birleştirir (satır sırasıyla DEĞİL).
    2. Her ham kolonu bir SDG başlığına ya da "kapsam dışı" grubuna atar, eksik oranını yazar.
    3. Her başlık için aday göstergeleri üretir (0/1 bayraklar, mahalle oranına çevrilir).
    4. Her göstergeyi beş kuralla kontrol eder: eksik veri, nadirlik, tutarlılık,
       mahalle örneklemi ve aynı başlıktaki göstergelerle korelasyon.
    5. Seçilen ve elenen göstergeleri nedenleriyle Excel'e, grafikleri PNG'ye yazar.
       02_kumeleme.py'nin okuyacağı mahalle tablosunu CSV olarak kaydeder.

Çalıştırma:
    python 01_eda.py --veri <xlsx klasörü> --cikti cikti/01_eda
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 0. AYARLAR
# ---------------------------------------------------------------------------
DOSYALAR = ["boluma", "bolumb", "bolumc", "bolumd1", "bolumd2", "bolumd3", "bolumd4"]

MIN_HANE_MAHALLE = 15     # mahalle oranı hesaplamak için en az hane sayısı
ESIK_EKSIK = 0.30         # soruyu alması gereken kişilerin %30'undan fazlası boşsa ele
ESIK_NADIR = 0.02         # İstanbul genelinde %2'den az görülen durum mahallede ~1 vakadır, ele
ESIK_KORELASYON = 0.85    # aynı başlıkta |r| >= 0.85 olan iki göstergeden biri gereksiz
ESIK_MAHALLE_CEVAP = 10   # mahalle başına medyan cevap bunun altındaysa ele
ESIK_UYARI_CEVAP = 20     # bunun altındaysa (D modülleri) elemeden uyarı yaz

# Başlıklar: SDG ana hedefleri (alt hedef yok)
BASLIKLAR = {
    "Yoksulluk": "SDG 1",
    "Sağlık": "SDG 3",
    "Eğitim ve dijital erişim": "SDG 4",
    "İstihdam": "SDG 8",
    "Konut ve deprem güvenliği": "SDG 11",
    "Kent hizmetleri": "SDG 11",
    "Atık ve geri dönüşüm": "SDG 12",
    "Sosyal yardım": "SDG 1",
    "Asayiş ve güvenlik": "SDG 16",
}

# Sosyal yardımda 8 ilçede ihtiyaç sorusu (B19b) yalnızca yardım alanlara sorulmuş
SY_TUTARSIZ_ILCELER = ["ARNAVUTKÖY", "AVCILAR", "BAHÇELİEVLER", "BAĞCILAR",
                       "BÜYÜKÇEKMECE", "KÜÇÜKÇEKMECE", "SİLİVRİ", "ÇATALCA"]

# Ölçek cevaplarını "olumsuz" bayrağa çevirmek için
MEMNUN_DEGIL = ["Memnun Değilim", "Hiç Memnun Değilim"]
GUVEN_AZ = ["Az", "Çok Az"]
OLAY_SIK = ["Sıklıkla Yaşanıyor", "Çok Sık Yaşanıyor"]

CALISAN_ON_EK = ("İşçi /", "Yönetici", "Tek Başına", "Serbest Nitelikli", "Ücretli Kıdemli",
                 "Emekli Çalışıyor", "Seyyar", "Ordu", "Çiftçi", "Ustabaşı", "İşyeri Sahibi")
ISSIZ = ["İşsiz/Ek Gelir Yok", "İşsiz/Ek Gelir Var"]
CALISMA_YASI = ["18-25", "26-33", "34-41", "42-49", "50-57", "58-65"]


# ---------------------------------------------------------------------------
# 1. VERİYİ OKU VE BİRLEŞTİR
# ---------------------------------------------------------------------------
def oku(veri_dir: Path, onbellek: Path) -> dict:
    """xlsx dosyalarını okur (ilk okumada parquet önbelleği oluşturur), metinleri temizler."""
    onbellek.mkdir(parents=True, exist_ok=True)
    tablolar = {}
    for f in DOSYALAR:
        pq = onbellek / f"{f}.parquet"
        if pq.exists():
            df = pd.read_parquet(pq)
        else:
            df = pd.read_excel(veri_dir / f"{f}.xlsx", dtype=str, engine="openpyxl")
            df.to_parquet(pq)
        # Excel'den gelen bozuk karakterler ve boş değerler
        df = df.apply(lambda s: s.str.replace("â€“", "–", regex=False)
                                 .str.replace("â€™", "’", regex=False))
        df = df.replace({"None": np.nan, "": np.nan})
        tablolar[f] = df
    return tablolar


def birlestir(t: dict) -> pd.DataFrame:
    """Hane düzeyindeki tüm dosyaları haneID ile birleştirir.

    D1-D4 dosyalarının satır sırası B dosyasıyla aynı DEĞİL. Satır sırasıyla birleştirmek
    cevapları yanlış haneye bağlar (mahalle eşleşmesi %32-41). haneID ile eşleşme %100.
    C ve D dosyalarında tekrarlanan demografik kolonlar atılır.
    """
    hane = t["bolumb"].copy()
    tekrar = re.compile(r"^(sec_kisi_id|hane_kisi_id|(C|D\d)(ilceid|ilce|mahalleid|mahalle|ses_skor|SES_skor"
                        r"|yas_araligi|cinsiyet|medeni_durum|egitim_durumu|ogrenci_mi|okul_turu|okul_tipi"
                        r"|calisma_durumu|meslek|mulkB7|konut_tur))$")
    for f in ["bolumc", "bolumd1", "bolumd2", "bolumd3", "bolumd4"]:
        d = t[f]
        tutulacak = ["haneID"] + [c for c in d.columns if c != "haneID" and not tekrar.search(c)]
        mahalle_kolonu = [c for c in d.columns if c.lower().endswith("mahalleid")][0]
        kontrol = hane[["haneID", "Bmahalleid"]].merge(d[["haneID", mahalle_kolonu]], on="haneID")
        assert (kontrol.Bmahalleid == kontrol[mahalle_kolonu]).all(), f"{f}: haneID eşleşmesi bozuk"
        hane = hane.merge(d[tutulacak], on="haneID", how="left", validate="one_to_one")
    hane = hane.rename(columns={"Bilce": "ilce", "Bmahalleid": "mahalle_id", "Bmahalle": "mahalle"})
    return hane


# ---------------------------------------------------------------------------
# 2. HAM KOLON ENVANTERİ: her kolon hangi başlığa ait, ne kadar eksik?
# ---------------------------------------------------------------------------
# (desen, başlık ya da kapsam dışı grubu, not)
KOLON_HARITASI = [
    (r"^(haneID|sec_kisi_id|hane_kisi_id)$", "Kimlik", "Birleştirme anahtarı"),
    (r"(ilce|mahalle|[Mm]ahid)", "Kimlik", "Konum (gruplama için kullanılır)"),
    (r"^[A-D]\d?(ses|SES)_skor|^[ABCD]\d?(yas_araligi|cinsiyet|medeni_durum|mulkB7|konut_tur)$",
     "Demografi", "Kişi/hane özelliği; C ve D dosyalarında B'nin aynısı tekrar ediyor"),
    (r"^[ABCD]\d?(egitim_durumu|ogrenci_mi|okul_turu|okul_tipi)$", "Eğitim ve dijital erişim", "Eğitim durumu"),
    (r"^[ABCD]\d?(calisma_durumu|meslek)$|^A(ev_hanimi|calisilan|calismama)", "İstihdam", "Çalışma durumu"),
    (r"^A1|^B1kronik", "Sağlık", "Kronik hastalık"),
    (r"^A2|^B2", "Sağlık", "Engellilik"),
    (r"^A3|^B3", "Sağlık", "Psikolojik rahatsızlık"),
    (r"^B4|^B5", "Sağlık", "Özel bakım gerektiren durumlar"),
    (r"^B6", "Kapsam dışı", "Çocuk bakımını kimin yaptığı; ihtiyaç göstergesi değil"),
    (r"^B0|^B7|^B8|^B9|^B10|^B11|^B12|^B13", "Konut ve deprem güvenliği", "Konut, bina, deprem, ısınma"),
    (r"^B14", "Eğitim ve dijital erişim", "Evdeki cihazlar ve internet"),
    (r"^B15", "Kapsam dışı", "Evcil hayvan"),
    (r"^B16|^b16|^B17", "Atık ve geri dönüşüm", "Atık ayrıştırma"),
    (r"^B18", "Yoksulluk", "Araç sahipliği"),
    (r"^B19", "Sosyal yardım", "Sosyal yardım alma ve ihtiyaç beyanı (3. script'te modelin de hedefi)"),
    (r"^B20", "Kapsam dışı", "Alışveriş yeri tercihi"),
    (r"^C1|^C2", "Kapsam dışı", "Göç geçmişi ve hanede konuşulan dil: ihtiyaç değil, kişi özelliği"),
    (r"^C3", "Kent hizmetleri", "Mahalle hizmet memnuniyeti"),
    (r"^C4", "Kapsam dışı", "İstanbul'un en büyük 3 sorunu: şehir algısı, mahalleye ait değil"),
    (r"^D11|^D14a", "Sağlık", "Sağlık algısı ve spor (D1 modülü)"),
    (r"^D12", "Sağlık", "Duygu durumu (D1 modülü)"),
    (r"^D13|^D19", "Yoksulluk", "Ekonomik durum algısı ve tatil (D1 modülü)"),
    (r"^D14b|^D15|^D16|^D17|^D18|^D110", "Kapsam dışı", "Hobi, kültür, zaman kullanımı"),
    (r"^D2intmem", "Kent hizmetleri", "İnternet hizmeti memnuniyeti (D2 modülü)"),
    (r"^D21|^D26", "Kapsam dışı", "Haber kaynağı ve alışveriş alışkanlığı"),
    (r"^D24", "Eğitim ve dijital erişim", "Dijital beceriler (D2 modülü)"),
    (r"^D31|^D32|^D35", "Asayiş ve güvenlik", "Güven, mahalle olayları, aidiyet (D3 modülü)"),
    (r"^D33|^D34|^D36|^D37", "Kapsam dışı", "Değerler ve görüşler"),
    (r"^D38|^D39|^D310", "Kapsam dışı", "Toplumsal cinsiyet (ev işi paylaşımı, kadın sorunları, sahiplik): kişisel tutum, mahalle ihtiyacı değil"),
    (r"^D41", "Kapsam dışı", "Dışlanma (D4 modülü, %5 evet; nedenler çok seyrek)"),
    (r"^D42", "Kapsam dışı", "STK üyeliği"),
    (r"^D43", "Kent hizmetleri", "Musluk suyu (D4 modülü)"),
    (r"^D44|^D45|^D46", "Kapsam dışı", "Sokak hayvanları, sokak sanatçıları"),
]


def kolon_envanteri(t: dict) -> pd.DataFrame:
    satirlar = []
    for f, df in t.items():
        for c in df.columns:
            s = df[c]
            grup, notu = "Kapsam dışı", "Başlıklarla ilgisiz"
            for desen, g, n in KOLON_HARITASI:
                if re.search(desen, c):
                    grup, notu = g, n
                    break
            satirlar.append({
                "dosya": f, "kolon": c, "başlık/grup": grup, "not": notu,
                "eksik_%": round(s.isna().mean() * 100, 1),
                "'0'_%": round((s == "0").mean() * 100, 1),
                "farklı_değer": s.nunique(),
                "en_sık_değer": str(s.mode().iloc[0])[:40] if s.notna().any() else "",
            })
    return pd.DataFrame(satirlar)


# ---------------------------------------------------------------------------
# 3. ADAY GÖSTERGELER
# ---------------------------------------------------------------------------
# Kişi düzeyi göstergelerde eksik oranı, soruyu alması gereken kitle içinde hesaplanır
# (ör. işsizlik için 18-65 yaş). gösterge -> (kitle maskesi, eksik maskesi)
KITLE_EKSIK = {}


def bayrak(kosul, gecerli) -> pd.Series:
    """1 = durum var, 0 = yok, NaN = soru sorulmamış / cevap yok."""
    out = pd.Series(np.where(kosul, 1.0, 0.0), index=kosul.index)
    out[~gecerli] = np.nan
    return out


def secili(s: pd.Series) -> pd.Series:
    """Çoklu seçim kolonu: '0' ya da boş = seçilmedi."""
    return s.notna() & (s != "0")


def kisi_gostergeleri(a: pd.DataFrame) -> pd.DataFrame:
    """Kişi düzeyi göstergeler (Bölüm A). Mahalle oranı kişiler üzerinden hesaplanır."""
    calisma = a.Acalisma_durumu
    calisiyor = calisma.fillna("").str.startswith(CALISAN_ON_EK)
    issiz = calisma.isin(ISSIZ)
    calisma_yasi = a.Ayas_araligi.isin(CALISMA_YASI)
    yetiskin25 = ~a.Ayas_araligi.isin(["0-17", "18-25"])
    genc = a.Ayas_araligi == "18-25"
    egitim = a.Aegitim_durumu
    egitim_bilinen = egitim.notna() & ~egitim.isin(["BİLMİYOR", "DİĞER"])

    K = pd.DataFrame({"haneID": a.haneID, "ilce": a.Ailce, "mahalle_id": a.Amahid})
    K["issizlik"] = bayrak(issiz, calisma_yasi & (calisiyor | issiz))
    K["genc_issizlik"] = bayrak(issiz, genc & (calisiyor | issiz))
    K["kadin_calismiyor"] = bayrak(~calisiyor, calisma_yasi & (a.Acinsiyet == "KADIN") & calisma.notna())
    K["duzensiz_is"] = bayrak(calisma.isin(["İşçi / Hizmetli (Düzensiz, zaman zaman çalışan)", "Seyyar Satıcı"]),
                              calisma_yasi & calisiyor)
    K["neet_18_25"] = bayrak(~calisiyor & (a.Aogrenci_mi == "HAYIR"),
                             genc & calisma.notna() & a.Aogrenci_mi.notna())
    yetiskin = ~a.Ayas_araligi.eq("0-17")
    bos_calisma = calisma.isna()
    KITLE_EKSIK.update({
        "issizlik": (calisma_yasi, bos_calisma),
        "genc_issizlik": (genc, bos_calisma),
        "kadin_calismiyor": (calisma_yasi & (a.Acinsiyet == "KADIN"), bos_calisma),
        "duzensiz_is": (calisma_yasi & calisiyor, pd.Series(False, index=a.index)),
        "neet_18_25": (genc, bos_calisma | a.Aogrenci_mi.isna()),
        "okuryazar_degil": (yetiskin, ~egitim_bilinen),
        "en_fazla_ilkokul": (yetiskin25, ~egitim_bilinen),
        "universite_mezunu": (yetiskin25, ~egitim_bilinen),
    })
    K["okuryazar_degil"] = bayrak(egitim == "OKUMA-YAZMA BİLMİYOR", ~a.Ayas_araligi.eq("0-17") & egitim_bilinen)
    K["en_fazla_ilkokul"] = bayrak(egitim.isin(["OKUMA-YAZMA BİLMİYOR", "İLKOKUL"]), yetiskin25 & egitim_bilinen)
    K["universite_mezunu"] = bayrak(egitim.isin(["ÜNİVERSİTE", "YÜKSEKOKUL", "YÜKSEK LİSANS", "DOKTORA"]),
                                    yetiskin25 & egitim_bilinen)
    return K


def hane_ozetleri(a: pd.DataFrame) -> pd.DataFrame:
    """Kişi dosyasından hane düzeyine taşınan bilgiler."""
    calisiyor = a.Acalisma_durumu.fillna("").str.startswith(CALISAN_ON_EK)
    kronik = a.filter(regex="^A1").eq("Var").any(axis=1)
    g = pd.DataFrame({
        "haneID": a.haneID,
        "kisi": 1,
        "calisma_yasi": a.Ayas_araligi.isin(CALISMA_YASI),
        "calisan": calisiyor,
        "yasli": a.Ayas_araligi == "66+",
        "ogrenci": a.Aogrenci_mi == "EVET",
        "kronik_kisi": kronik,
    }).groupby("haneID").sum()
    return g


def hane_gostergeleri(h: pd.DataFrame, oz: pd.DataFrame) -> pd.DataFrame:
    """Hane düzeyi göstergeler. Kolon adı -> (başlık, açıklama, kaynak kolonlar)."""
    h = h.merge(oz, left_on="haneID", right_index=True, how="left")
    H = pd.DataFrame({"haneID": h.haneID, "ilce": h.ilce, "mahalle_id": h.mahalle_id})
    tum = pd.Series(True, index=h.index)

    # --- Yoksulluk (SDG 1)
    H["ses_d_e"] = bayrak(h.BSES_skor.isin(["D", "E"]), h.BSES_skor.notna())
    H["arac_yok"] = bayrak(h.B18amvm_arac == "Yok", h.B18amvm_arac.isin(["Var", "Yok"]))
    H["komur_odun_isinma"] = bayrak(secili(h.B12i_komur), tum)
    H["kiraci"] = bayrak(h.BmulkB7 == "Kiracı", tum)
    oda = h.B9oda.str.extract(r"^(\d)\+(\d)").astype(float).sum(axis=1).replace(0, np.nan)
    H["oda_basi_2den_fazla_kisi"] = bayrak(h.kisi / oda > 2, oda.notna())
    eko = h.D13ekoseviye
    H["ekonomik_durum_dusuk"] = bayrak(eko.isin(["Düşük", "Orta-düşük"]), eko.notna())
    H["maddi_nedenle_tatil_yok"] = bayrak(h.D19tysebep == "Maddi sebepler", h.D19sehirdisitatil.notna())

    # --- Sağlık (SDG 3)
    H["kronik_hastali_hane"] = bayrak(h.B1kronik_has == "EVET", tum)
    H["kronik_hastali_hane_A"] = bayrak(h.kronik_kisi > 0, tum)
    H["engelli_bireyli_hane"] = bayrak(h.B2engelli == "EVET", tum)
    H["psikolojik_rahatsizlik"] = bayrak(h.B3psiko == "EVET", tum)
    ozel = (h.B4_down != "Yok") | (h.B4_otizm != "Yok") | (h.B5_alzh != "Yok") | (h.B5_demans != "Yok")
    H["ozel_bakim_gerektiren"] = bayrak(ozel, tum)
    H["yasli_bireyli_hane"] = bayrak(h.yasli > 0, tum)
    zorluk = h.filter(regex="^B2aeng_").isin(["Tamamen", "Kısmen"]).any(axis=1)
    H["engelli_erisim_zorlugu"] = bayrak(zorluk, h.B2engelli == "EVET")
    H["saglik_kotu"] = bayrak(h.D11saglikdurum.isin(["Kötü", "Çok kötü"]), h.D11saglikdurum.notna())
    H["spor_yapmiyor"] = bayrak(h.D14aortspor == "Yapmıyorum", h.D14aortspor.notna())
    H["stres_cok_fazla"] = bayrak(h.D12duygu_stres == "Çok Fazla", h.D12duygu_stres.notna())

    # --- Eğitim ve dijital erişim (SDG 4)
    cihaz = secili(h.B14e_laptop) | secili(h.B14e_tablet) | secili(h.B14e_m_pc)
    H["internet_yok"] = bayrak(~secili(h.B14e_int), tum)
    H["bilgisayar_tablet_yok"] = bayrak(~cihaz, tum)
    H["ogrencili_hanede_cihaz_yok"] = bayrak(~cihaz, h.ogrenci > 0)
    H["edevlet_yapamiyor"] = bayrak(~secili(h.D24biryardim_edevlet), h.D2intmem_hiz.notna()
                                    | h.filter(regex="^D24").notna().any(axis=1))
    H["cihaz_hicbiri_isaretli"] = bayrak(secili(h.B14e_hicbiri), tum)

    # --- İstihdam (SDG 8)
    H["calisani_olmayan_hane"] = bayrak(h.calisan == 0, h.calisma_yasi > 0)

    # --- Konut ve deprem güvenliği (SDG 11)
    risk = h.B11aev_risk
    # Kentsel dönüşüm yapılmış binalarda risk sorusu sorulmamış ('0'): riskli değil sayılır
    risk_gecerli = risk.isin(["Evet", "Hayır", "Bilmiyorum"]) | (h.B11kentseld == "Kentsel dönüşüm yapıldı")
    H["evini_riskli_buluyor"] = bayrak(risk == "Evet", risk_gecerli)
    H["ev_riskini_bilmiyor"] = bayrak(risk == "Bilmiyorum", risk_gecerli)
    H["kentsel_donusum_gerekli"] = bayrak(h.B11kentseld == "Evet", h.B11kentseld != "0")
    H["riskli_ama_odemez"] = bayrak((risk == "Evet") & (h.B11ckducret == "Üste ücret vermem"), risk_gecerli)
    bina_yasi = pd.to_numeric(h.B8bina_yas, errors="coerce").replace(0, np.nan)   # '0' = bilinmiyor
    H["bina_30_yas_ustu"] = bayrak(bina_yasi >= 30, bina_yasi.notna())
    m2 = pd.to_numeric(h.B10netm2, errors="coerce").replace(0, np.nan)            # '0' = bilinmiyor
    H["kisi_basi_20m2_alti"] = bayrak(m2 / h.kisi < 20, m2.notna())
    H["gecekondu"] = bayrak(h.Bkonut_tur == "Gecekondu", h.Bkonut_tur != "0")
    H["mustakil_ev"] = bayrak(h.Bkonut_tur == "Müstakil", h.Bkonut_tur != "0")
    H["bina_olanagi_yok"] = bayrak(secili(h.B13b_hicbiri), tum)

    # --- Kent hizmetleri (SDG 11)
    for c in [c for c in h.columns if c.startswith("C3mahmem_")]:
        H["memnun_degil_" + c.replace("C3mahmem_", "")] = bayrak(h[c].isin(MEMNUN_DEGIL), h[c] != "0")
    H["musluk_suyu_icmiyor"] = bayrak(h.D43amusluk == "Hayır, kullanmıyorum", h.D43amusluk.notna())
    H["internet_hizi_memnun_degil"] = bayrak(h.D2intmem_hiz == "Memnun Değilim",
                                             h.D2intmem_hiz.notna() & (h.D2intmem_hiz != "Emin Değilim / Fikrim Yok"))

    # --- Atık ve geri dönüşüm (SDG 12)
    H["atik_ayristirmiyor"] = bayrak(h.B16agerid == "Hayır", h.B16agerid.notna())
    H["yakinda_geri_donusum_unitesi_yok"] = bayrak(secili(h.B16cngeridy_unite), tum)
    H["nasil_ayristirilir_bilmiyor"] = bayrak(secili(h.B16cangeridy_nasbilmeme), tum)

    # --- Sosyal yardım (SDG 1): mevcut durum
    # İhtiyaç sorusu (B19b) 8 ilçede yalnızca yardım alanlara sorulmuş: bu ilçelerde ihtiyaç göstergeleri boş
    alir = h.B19asosyard
    ihtiyac = h.B19bsosyar_iyok
    tutarli = ~h.ilce.isin(SY_TUTARSIZ_ILCELER) & ihtiyac.notna() & (ihtiyac != "0")
    H["sosyal_yardim_aliyor"] = bayrak(alir == "Evet", alir.isin(["Evet", "Hayır"]))
    H["yardim_ihtiyaci_beyan"] = bayrak(ihtiyac != "Yardıma ihtiyaç yok", tutarli)
    H["ihtiyaci_var_ama_almiyor"] = bayrak((ihtiyac != "Yardıma ihtiyaç yok") & (alir == "Hayır"),
                                           tutarli & alir.isin(["Evet", "Hayır"]))
    H["gida_yardimi_ihtiyaci"] = bayrak(ihtiyac == "Gıda yardımına ihtiyaç var", tutarli)
    H["kira_fatura_yardimi_ihtiyaci"] = bayrak(ihtiyac.fillna("").str.startswith("Kira/fatura"), tutarli)

    # --- Asayiş ve güvenlik (SDG 16)  (D3 modülü, hanelerin ~%24'ü)
    H["gece_mahallede_guvensiz"] = bayrak(h.D31guven_ycgece.isin(GUVEN_AZ), h.D31guven_ycgece.notna())
    H["gunduz_mahallede_guvensiz"] = bayrak(h.D31guven_ycevgunduz.isin(GUVEN_AZ), h.D31guven_ycevgunduz.notna())
    H["evde_guvensiz"] = bayrak(h.D31guven_evb.isin(GUVEN_AZ), h.D31guven_evb.notna())
    H["istanbulda_gece_guvensiz"] = bayrak(h.D31guven_istgece.isin(GUVEN_AZ), h.D31guven_istgece.notna())
    for c in [c for c in h.columns if c.startswith("D32olay_")]:
        H["sik_" + c.replace("D32olay_", "")] = bayrak(h[c].isin(OLAY_SIK), h[c].notna())
    H["mahalleye_ait_hissetmiyor"] = bayrak(h.D35ait_mahalle.isin(["Ait hissetmiyorum", "Hiç ait hisstemiyorum"]),
                                            h.D35ait_mahalle.notna())
    return H


# Gösterge kataloğu: başlık, açıklama, düzey, kaynak
KATALOG = {
    # Yoksulluk
    "ses_d_e": ("Yoksulluk", "SES grubu D veya E", "hane", "BSES_skor"),
    "arac_yok": ("Yoksulluk", "Hanede otomobil yok", "hane", "B18amvm_arac"),
    "komur_odun_isinma": ("Yoksulluk", "Kömür/odun sobasıyla ısınıyor", "hane", "B12i_komur"),
    "kiraci": ("Yoksulluk", "Kiracı", "hane", "BmulkB7"),
    "oda_basi_2den_fazla_kisi": ("Yoksulluk", "Oda başına 2'den fazla kişi (kalabalık)", "hane", "B9oda + kişi sayısı"),
    "ekonomik_durum_dusuk": ("Yoksulluk", "Ekonomik durumunu düşük/orta-düşük görüyor", "D1 modülü", "D13ekoseviye"),
    "maddi_nedenle_tatil_yok": ("Yoksulluk", "Maddi nedenle tatile gidemiyor", "D1 modülü", "D19"),
    # Sağlık
    "kronik_hastali_hane": ("Sağlık", "Hanede kronik hasta var", "hane", "B1kronik_has"),
    "kronik_hastali_hane_A": ("Sağlık", "Hanede kronik hasta var (kişi listesinden)", "hane", "A1*"),
    "engelli_bireyli_hane": ("Sağlık", "Hanede engelli birey var", "hane", "B2engelli"),
    "psikolojik_rahatsizlik": ("Sağlık", "Hanede psikolojik rahatsızlığı olan var", "hane", "B3psiko"),
    "ozel_bakim_gerektiren": ("Sağlık", "Down/otizm/Alzheimer/demans", "hane", "B4, B5"),
    "yasli_bireyli_hane": ("Sağlık", "Hanede 66 yaş üstü birey var", "hane", "Ayas_araligi"),
    "engelli_erisim_zorlugu": ("Sağlık", "Engelli birey ulaşım/kaldırım/sağlıkta zorlanıyor", "engelli haneler", "B2a*"),
    "saglik_kotu": ("Sağlık", "Sağlığını kötü buluyor", "D1 modülü", "D11saglikdurum"),
    "spor_yapmiyor": ("Sağlık", "Hiç spor yapmıyor", "D1 modülü", "D14aortspor"),
    "stres_cok_fazla": ("Sağlık", "Çok fazla stres yaşıyor", "D1 modülü", "D12duygu_stres"),
    # Eğitim
    "okuryazar_degil": ("Eğitim ve dijital erişim", "Okuma yazma bilmiyor (18+)", "kişi", "Aegitim_durumu"),
    "en_fazla_ilkokul": ("Eğitim ve dijital erişim", "En fazla ilkokul mezunu (26+)", "kişi", "Aegitim_durumu"),
    "universite_mezunu": ("Eğitim ve dijital erişim", "Üniversite mezunu (26+)", "kişi", "Aegitim_durumu"),
    "neet_18_25": ("Eğitim ve dijital erişim", "Genç (18-25) ne okulda ne işte", "kişi", "Acalisma_durumu, Aogrenci_mi"),
    "internet_yok": ("Eğitim ve dijital erişim", "Evde internet yok", "hane", "B14e_int"),
    "bilgisayar_tablet_yok": ("Eğitim ve dijital erişim", "Evde bilgisayar/tablet yok", "hane", "B14e_laptop/tablet/m_pc"),
    "ogrencili_hanede_cihaz_yok": ("Eğitim ve dijital erişim", "Öğrenci olan hanede bilgisayar/tablet yok", "öğrencili haneler", "B14e + Aogrenci_mi"),
    "edevlet_yapamiyor": ("Eğitim ve dijital erişim", "e-Devlet işlemini kendi yapamıyor", "D2 modülü", "D24biryardim_edevlet"),
    "cihaz_hicbiri_isaretli": ("Eğitim ve dijital erişim", "Cihaz listesinde 'hiçbiri' işaretli", "hane", "B14e_hicbiri"),
    # İstihdam
    "issizlik": ("İstihdam", "İşsizlik oranı (18-65, işgücü içinde)", "kişi", "Acalisma_durumu"),
    "genc_issizlik": ("İstihdam", "Genç işsizlik (18-25)", "kişi", "Acalisma_durumu"),
    "kadin_calismiyor": ("İstihdam", "Çalışma yaşındaki kadın çalışmıyor", "kişi", "Acalisma_durumu, Acinsiyet"),
    "duzensiz_is": ("İstihdam", "Düzensiz işte / seyyar çalışıyor", "kişi", "Acalisma_durumu"),
    "calisani_olmayan_hane": ("İstihdam", "Çalışma yaşında kimse çalışmıyor", "hane", "Acalisma_durumu"),
    # Konut
    "evini_riskli_buluyor": ("Konut ve deprem güvenliği", "Evini depreme karşı riskli buluyor", "hane", "B11aev_risk"),
    "ev_riskini_bilmiyor": ("Konut ve deprem güvenliği", "Evinin deprem riskini bilmiyor", "hane", "B11aev_risk"),
    "kentsel_donusum_gerekli": ("Konut ve deprem güvenliği", "Binasının dönüşüme ihtiyacı var diyor", "hane", "B11kentseld"),
    "riskli_ama_odemez": ("Konut ve deprem güvenliği", "Riskli ama dönüşüme ücret ödemez", "hane", "B11aev_risk, B11ckducret"),
    "bina_30_yas_ustu": ("Konut ve deprem güvenliği", "Bina 30 yaş üstü", "hane", "B8bina_yas"),
    "kisi_basi_20m2_alti": ("Konut ve deprem güvenliği", "Kişi başı 20 m² altı", "hane", "B10netm2"),
    "gecekondu": ("Konut ve deprem güvenliği", "Gecekonduda yaşıyor", "hane", "Bkonut_tur"),
    "mustakil_ev": ("Konut ve deprem güvenliği", "Müstakil evde yaşıyor", "hane", "Bkonut_tur"),
    "bina_olanagi_yok": ("Konut ve deprem güvenliği", "Binada asansör/kapıcı/otopark/balkon yok", "hane", "B13b_hicbiri"),
    # Kent hizmetleri
    **{f"memnun_degil_{k}": ("Kent hizmetleri", f"Memnun değil: {v}", "hane", f"C3mahmem_{k}") for k, v in {
        "hava": "hava kalitesi", "su": "su", "ses": "gürültü", "temiz": "temizlik", "aydin": "aydınlatma",
        "kanaliz": "kanalizasyon", "elektrik": "elektrik", "ttasima": "toplu taşıma", "kaldirim": "kaldırım",
        "yesila": "yeşil alan", "internet": "internet altyapısı"}.items()},
    "musluk_suyu_icmiyor": ("Kent hizmetleri", "Musluk suyunu içmiyor", "D4 modülü", "D43amusluk"),
    "internet_hizi_memnun_degil": ("Kent hizmetleri", "İnternet hızından memnun değil", "D2 modülü", "D2intmem_hiz"),
    # Atık
    "atik_ayristirmiyor": ("Atık ve geri dönüşüm", "Atıkları hiç ayrıştırmıyor", "hane", "B16agerid"),
    "yakinda_geri_donusum_unitesi_yok": ("Atık ve geri dönüşüm", "Yakında geri dönüşüm ünitesi yok", "hane", "B16cngeridy_unite"),
    "nasil_ayristirilir_bilmiyor": ("Atık ve geri dönüşüm", "Nasıl ayrıştıracağını bilmiyor", "hane", "B16cangeridy_nasbilmeme"),
    # Sosyal yardım
    "sosyal_yardim_aliyor": ("Sosyal yardım", "Sosyal yardım alıyor", "hane", "B19asosyard"),
    "yardim_ihtiyaci_beyan": ("Sosyal yardım", "Yardıma ihtiyacı olduğunu söylüyor", "31 ilçe", "B19bsosyar_iyok"),
    "ihtiyaci_var_ama_almiyor": ("Sosyal yardım", "İhtiyacı var ama yardım almıyor", "31 ilçe", "B19a, B19b"),
    "gida_yardimi_ihtiyaci": ("Sosyal yardım", "Gıda yardımına ihtiyaç var", "31 ilçe", "B19bsosyar_iyok"),
    "kira_fatura_yardimi_ihtiyaci": ("Sosyal yardım", "Kira/fatura yardımına ihtiyaç var", "31 ilçe", "B19bsosyar_iyok"),
    # Asayiş
    "gece_mahallede_guvensiz": ("Asayiş ve güvenlik", "Gece mahallesinde kendini güvende hissetmiyor", "D3 modülü", "D31guven_ycgece"),
    "gunduz_mahallede_guvensiz": ("Asayiş ve güvenlik", "Gündüz mahallesinde güvende hissetmiyor", "D3 modülü", "D31guven_ycevgunduz"),
    "evde_guvensiz": ("Asayiş ve güvenlik", "Evinde güvende hissetmiyor", "D3 modülü", "D31guven_evb"),
    "istanbulda_gece_guvensiz": ("Asayiş ve güvenlik", "İstanbul'da gece güvende hissetmiyor", "D3 modülü", "D31guven_istgece"),
    **{f"sik_{k}": ("Asayiş ve güvenlik", f"Mahallede sık: {v}", "D3 modülü", f"D32olay_{k}") for k, v in {
        "hirsiz": "hırsızlık", "gasp": "gasp", "arach": "araç hırsızlığı", "sokalkol": "sokakta alkol",
        "sokuyus": "sokakta madde kullanımı", "sokkavga": "sokak kavgası", "staciz": "sokak tacizi",
        "ftaciz": "fiziksel taciz", "kumar": "kumar", "arkaza": "'arkaza' (açıklaması yok)", "mafya": "çete/mafya"}.items()},
    "mahalleye_ait_hissetmiyor": ("Asayiş ve güvenlik", "Mahallesine ait hissetmiyor", "D3 modülü", "D35ait_mahalle"),
}

# Verinin kendisinden görülen, sayısal kuralla yakalanamayan sorunlar (kanıtı Excel'de)
BILINEN_SORUNLAR = {
    "kronik_hastali_hane_A": "B1 kronik hastalık sorusuyla birebir aynı (hanelerin %100'ünde aynı cevap)",
    "universite_mezunu": "İhtiyacı değil avantajı ölçüyor; eğitim düzeyini 'en fazla ilkokul' temsil ediyor (r = -0.68)",
    "stres_cok_fazla": "Anketör etkisi şüphesi: ilçeler arasında %2 ile %35 arası uç fark (Bağcılar %2)",
    "cihaz_hicbiri_isaretli": "Tutarsız: 'hiçbiri' işaretleyen 11 bin hane internet de işaretlemiş",
    "mustakil_ev": "Saha kodlaması: Bağcılar, Bahçelievler, Avcılar'da hanelerin neredeyse tamamı 'müstakil'",
    "bina_olanagi_yok": "Müstakil kodlamasıyla aynı saha sorunu (ilçe farkı aşırı yüksek)",
    "istanbulda_gece_guvensiz": "Mahalleye değil şehre ait bir algı",
    "sik_arkaza": "Sorunun ne olduğu ankette açıklanmamış",
    "kiraci": "Kiracılık ihtiyaç değil konut durumu; en yüksek Fatih, Şişli, Beyoğlu gibi merkez ilçelerde (%50+)",
    "riskli_ama_odemez": "Yalnızca evini riskli bulanlara sorulmuş; 'evini riskli buluyor' ile neredeyse aynı",
}


def gosterge_ozetleri(H: pd.DataFrame, K: pd.DataFrame, mahalle_ok: pd.Index) -> tuple:
    """Her gösterge için İstanbul oranı, eksik oranı, mahalle örneklemi, mahalle oranları."""
    satirlar, mahalle_oran = [], {}
    for g, (baslik, aciklama, duzey, kaynak) in KATALOG.items():
        tablo = K if g in K.columns else H
        s = tablo[g]
        # Eksik oranı yalnızca herkese sorulan sorular için anlamlı. D modülleri tasarım gereği
        # hanelerin ~%25'ine, bazı sorular yalnızca belirli hanelere sorulmuştur (bunlar eksik sayılmaz).
        if g in KITLE_EKSIK:
            kitle, bos = KITLE_EKSIK[g]
            eksik = bos[kitle].mean()
        elif duzey == "hane" and g != "calisani_olmayan_hane":
            eksik = s.isna().mean()
        else:
            eksik = np.nan
        mah = tablo.loc[s.notna()].groupby("mahalle_id")[g].agg(["mean", "size"])
        mah = mah.loc[mah.index.intersection(mahalle_ok)]
        mahalle_oran[g] = mah["mean"]
        # İlçe etkisi: mahalle oranlarındaki farkın ne kadarı ilçeden geliyor (eta kare)
        ilce = tablo.drop_duplicates("mahalle_id").set_index("mahalle_id").ilce.reindex(mah.index)
        toplam = ((mah["mean"] - mah["mean"].mean()) ** 2).sum()
        ara = mah.groupby(ilce)["mean"].transform("mean")
        eta2 = ((ara - mah["mean"].mean()) ** 2).sum() / toplam if toplam > 0 else np.nan
        satirlar.append({
            "gösterge": g, "başlık": baslik, "SDG": BASLIKLAR[baslik], "açıklama": aciklama,
            "düzey": duzey, "kaynak_kolon": kaynak,
            "cevap_sayısı": int(s.notna().sum()),
            "eksik_%": round(eksik * 100, 1) if not np.isnan(eksik) else None,
            "İstanbul_%": round(s.mean() * 100, 1),
            "mahalle_başı_medyan_cevap": int(mah["size"].median()),
            "ilçe_eta2": round(eta2, 2),
        })
    return pd.DataFrame(satirlar), pd.DataFrame(mahalle_oran)


# ---------------------------------------------------------------------------
# 4. SEÇİM KURALLARI
# ---------------------------------------------------------------------------
def sec(ozet: pd.DataFrame, M: pd.DataFrame) -> tuple:
    """Kuralları sırayla uygular. Her elenen göstergenin tek bir ana nedeni yazılır."""
    ozet = ozet.copy()
    ozet["durum"], ozet["neden"] = "seçildi", ""

    def ele(maske, neden):
        hedef = maske & (ozet.durum == "seçildi")
        ozet.loc[hedef, "durum"] = "elendi"
        ozet.loc[hedef, "neden"] = neden

    # Kural 1: çok eksik
    ele(ozet["eksik_%"].fillna(0) > ESIK_EKSIK * 100,
        f"Çok eksik: soruyu alması gerekenlerin %{int(ESIK_EKSIK*100)}'ından fazlası boş ya da '0'")
    # Kural 2: tutarsızlık / saha etkisi / kapsam (veriden görülen, Excel'de kanıtlı)
    for g, neden in BILINEN_SORUNLAR.items():
        ele(ozet.gösterge == g, "Tutarsız ya da gereksiz: " + neden)
    # Kural 3: çok nadir
    ele(ozet["İstanbul_%"] < ESIK_NADIR * 100,
        f"Çok nadir: İstanbul genelinde %{int(ESIK_NADIR*100)}'nin altında, mahallede 1-2 vakaya dayanır")
    # Kural 4: mahalle başına çok az cevap (engelli hanelere sorulan soru gibi)
    ele(ozet["mahalle_başı_medyan_cevap"] < ESIK_MAHALLE_CEVAP,
        f"Mahalle başına çok az cevap (medyan < {ESIK_MAHALLE_CEVAP}): mahalle oranı güvenilmez")
    # Kural 5: aynı başlıkta neredeyse aynı bilgi (mahalle düzeyinde korelasyon)
    korelasyon_ciftleri = []
    for baslik in BASLIKLAR:
        adaylar = ozet[(ozet.başlık == baslik) & (ozet.durum == "seçildi")].gösterge.tolist()
        r = M[adaylar].corr()
        for i, g1 in enumerate(adaylar):
            for g2 in adaylar[i + 1:]:
                korelasyon_ciftleri.append({"başlık": baslik, "gösterge_1": g1, "gösterge_2": g2,
                                            "r": round(r.loc[g1, g2], 2)})
        # yüksek korelasyonlu çiftlerde, başlıktaki diğerleriyle ortalama korelasyonu daha yüksek olanı ele
        while True:
            aktif = ozet[(ozet.başlık == baslik) & (ozet.durum == "seçildi")].gösterge.tolist()
            r = M[aktif].corr().abs()
            r = r.mask(np.eye(len(r), dtype=bool), 0.0)
            if r.empty or r.values.max() < ESIK_KORELASYON:
                break
            g1, g2 = r.stack().idxmax()
            atilacak = g1 if r[g1].mean() >= r[g2].mean() else g2
            kalan = g2 if atilacak == g1 else g1
            ele(ozet.gösterge == atilacak,
                f"Gereksiz: '{kalan}' ile neredeyse aynı (mahalle düzeyinde r = {r.loc[g1, g2]:.2f})")

    # Uyarı (elemez): D modülü göstergelerinde mahalle başına cevap az
    ozet["uyarı"] = np.where(
        (ozet.durum == "seçildi") & (ozet["mahalle_başı_medyan_cevap"] < ESIK_UYARI_CEVAP),
        "Alt örneklem (mahalle başına ~10-20 cevap): mahalle sonucu dikkatle yorumlanmalı", "")
    return ozet, pd.DataFrame(korelasyon_ciftleri)


# ---------------------------------------------------------------------------
# 5. GRAFİKLER
# ---------------------------------------------------------------------------
def grafik_eksik(ozet: pd.DataFrame, yol: Path):
    """Herkese sorulan göstergelerde eksik oranı (en yüksek 15) ve %30 eleme sınırı.

    Not: çoklu seçim kolonlarında '0' = 'seçilmedi' demektir, eksik değildir. D modülleri ise
    tasarım gereği hanelerin ~%25'ine sorulmuştur. Bu yüzden ham kolonların boş oranı yerine
    göstergenin kendi kitlesi içindeki eksik oranı gösterilir.
    """
    e = ozet.dropna(subset=["eksik_%"]).nlargest(15, "eksik_%").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    renk = np.where(e["eksik_%"] > ESIK_EKSIK * 100, "#c0504d", "#2a7fb8")
    ax.barh(e.gösterge, e["eksik_%"], color=renk)
    ax.axvline(ESIK_EKSIK * 100, color="black", ls="--", lw=1)
    ax.text(ESIK_EKSIK * 100 + 1, 0, f"eleme sınırı %{int(ESIK_EKSIK*100)}", fontsize=8)
    ax.set_xlabel("Eksik ya da bilinmiyor (%)")
    ax.set_title("Göstergelerde eksik veri (en yüksek 15)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def grafik_korelasyon(M: pd.DataFrame, ozet: pd.DataFrame, yol: Path):
    """Seçilen göstergelerin mahalle düzeyinde korelasyonu (başlık sırasıyla)."""
    secilen = ozet[ozet.durum == "seçildi"]
    sira = secilen.gösterge.tolist()
    r = M[sira].corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(r, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(sira)), sira, rotation=90, fontsize=7)
    ax.set_yticks(range(len(sira)), sira, fontsize=7)
    # başlık sınırları
    sinir = secilen.reset_index(drop=True).groupby("başlık", sort=False).size().cumsum()
    for s in sinir.values[:-1]:
        ax.axhline(s - 0.5, color="black", lw=0.8)
        ax.axvline(s - 0.5, color="black", lw=0.8)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Korelasyon (r)")
    ax.set_title("Seçilen göstergelerin mahalle düzeyinde korelasyonu (çizgiler başlıkları ayırır)")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def grafik_secim(ozet: pd.DataFrame, yol: Path):
    """Başlık başına seçilen / elenen gösterge sayısı."""
    t = ozet.groupby(["başlık", "durum"]).size().unstack(fill_value=0).reindex(list(BASLIKLAR))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(t.index, t.get("seçildi", 0), color="#2a7fb8", label="Seçildi")
    ax.barh(t.index, t.get("elendi", 0), left=t.get("seçildi", 0), color="#c9c9c9", label="Elendi")
    ax.invert_yaxis()
    ax.set_xlabel("Gösterge sayısı")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. ANA AKIŞ
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="data", help="boluma..bolumd4.xlsx dosyalarının klasörü")
    p.add_argument("--cikti", default="cikti/01_eda")
    args = p.parse_args()
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    t = oku(Path(args.veri), Path(args.veri) / "_onbellek")
    print("Okundu:", {k: v.shape for k, v in t.items()})

    # Ham kolon envanteri
    envanter = kolon_envanteri(t)

    # Birleştirme ve göstergeler
    hane = birlestir(t)
    K = kisi_gostergeleri(t["boluma"])
    H = hane_gostergeleri(hane, hane_ozetleri(t["boluma"]))

    # Mahalle seçimi: en az MIN_HANE_MAHALLE hane
    hane_sayisi = hane.groupby("mahalle_id").size()
    mahalle_ok = hane_sayisi[hane_sayisi >= MIN_HANE_MAHALLE].index
    print(f"Mahalle: {hane_sayisi.size} toplam, {mahalle_ok.size} tanesinde >= {MIN_HANE_MAHALLE} hane")

    ozet, M = gosterge_ozetleri(H, K, mahalle_ok)
    ozet, ciftler = sec(ozet, M)

    # Kontrol tabloları (raporda kanıt olarak)
    kontrol = []
    k = hane[hane.ilce.isin(SY_TUTARSIZ_ILCELER)]
    kontrol.append(("B19b ihtiyaç sorusu 8 ilçede yalnızca yardım alanlarda dolu",
                    f"8 ilçede yardım almayıp 'ihtiyacım var' diyen: %{(k[k.B19asosyard=='Hayır'].B19bsosyar_iyok!='Yardıma ihtiyaç yok').mean()*100:.1f}; "
                    f"diğer 31 ilçede: %{(hane[~hane.ilce.isin(SY_TUTARSIZ_ILCELER) & (hane.B19asosyard=='Hayır')].B19bsosyar_iyok!='Yardıma ihtiyaç yok').mean()*100:.1f}"))
    kontrol.append(("A2isitme_engelli ile A2gorme_engelli birebir aynı",
                    f"aynı değer oranı %{(t['boluma'].A2isitme_engelli == t['boluma'].A2gorme_engelli).mean()*100:.1f}"))
    kontrol.append(("Bina yaşında '0' = bilinmiyor", f"'0' oranı %{(hane.B8bina_yas=='0').mean()*100:.1f}"))
    kontrol.append(("Net m²'de '0' = bilinmiyor", f"'0' oranı %{(hane.B10netm2=='0').mean()*100:.1f}"))
    dmod = pd.DataFrame({m: hane[c].notna() for m, c in
                         {"D1": "D13ekoseviye", "D2": "D2intmem_hiz", "D3": "D31guven_ycgece", "D4": "D43amusluk"}.items()})
    kontrol.append(("D modülleri dönüşümlü: her hane en fazla bir modül",
                    "cevaplayan payı " + ", ".join(f"{m} %{v*100:.0f}" for m, v in dmod.mean().items())
                    + f"; iki modül cevaplayan hane: {int((dmod.sum(axis=1) > 1).sum())}"))
    kontrol.append(("SES mahalle düzeyinde sabit",
                    f"mahallelerin %{(hane.groupby('mahalle_id').BSES_skor.nunique() == 1).mean()*100:.0f}'inde tek SES değeri"))
    stres = H.groupby("ilce").stres_cok_fazla.mean().mul(100)
    kontrol.append(("D12 stres ilçeler arası uç fark", f"en düşük %{stres.min():.0f}, en yüksek %{stres.max():.0f}"))
    kontrol = pd.DataFrame(kontrol, columns=["kontrol", "sonuç"])

    # Mahalle tablosu (02_kumeleme.py girdisi)
    # Tüm mahalleler yazılır (eşik yok). Cevap sayıları da yazılır: 02_kumeleme.py az cevaplı
    # mahallelerin kararına "az veriyle" uyarısı ekler.
    hane["_D1"], hane["_D3"], hane["_D4"] = (hane.D13ekoseviye.notna(), hane.D31guven_ycgece.notna(),
                                             hane.D43amusluk.notna())
    mahalle_bilgi = hane.groupby("mahalle_id").agg(ilce=("ilce", "first"), mahalle=("mahalle", "first"),
                                                   hane_sayisi=("haneID", "size"), cevap_D1=("_D1", "sum"),
                                                   cevap_D3=("_D3", "sum"), cevap_D4=("_D4", "sum"))
    secilen = ozet[ozet.durum == "seçildi"].gösterge.tolist()
    M_tum = pd.concat([H.groupby("mahalle_id")[[g for g in secilen if g in H.columns]].mean(),
                       K.groupby("mahalle_id")[[g for g in secilen if g in K.columns]].mean()], axis=1)
    mahalle_tablo = mahalle_bilgi.join(M_tum[secilen])

    # Kaydet
    with pd.ExcelWriter(cikti / "eda_sonuclari.xlsx") as w:
        pd.DataFrame({"sayfa": ["Ozet", "Gostergeler", "Korelasyon_ciftleri", "Veri_kontrolleri", "Kolon_envanteri",
                                "Baslik_ozeti"],
                      "açıklama": ["Başlık başına seçilen/elenen gösterge sayısı",
                                   "Tüm aday göstergeler: oran, eksik, örneklem, ilçe etkisi, durum ve neden",
                                   "Aynı başlıktaki gösterge çiftlerinin mahalle düzeyinde korelasyonu",
                                   "Bilinen veri sorunlarının sayısal kanıtı",
                                   "Tüm ham kolonlar: hangi başlığa atandı, eksik ve '0' oranı",
                                   "Ham kolonların başlıklara dağılımı"]}).to_excel(w, sheet_name="Icindekiler", index=False)
        ozet.groupby(["başlık", "durum"]).size().unstack(fill_value=0).reindex(list(BASLIKLAR)).to_excel(w, sheet_name="Ozet")
        ozet.to_excel(w, sheet_name="Gostergeler", index=False)
        ciftler.sort_values("r", key=abs, ascending=False).to_excel(w, sheet_name="Korelasyon_ciftleri", index=False)
        kontrol.to_excel(w, sheet_name="Veri_kontrolleri", index=False)
        envanter.to_excel(w, sheet_name="Kolon_envanteri", index=False)
        envanter.groupby(["başlık/grup", "not"]).size().rename("kolon_sayısı").to_excel(w, sheet_name="Baslik_ozeti")
    ozet.to_csv(cikti / "gostergeler.csv", index=False)
    mahalle_tablo.to_csv(cikti / "mahalle_gostergeleri.csv")

    grafik_eksik(ozet, cikti / "01_eksik_veri.png")
    grafik_secim(ozet, cikti / "02_secilen_elenen.png")
    grafik_korelasyon(M, ozet, cikti / "03_korelasyon.png")

    print(ozet.groupby(["başlık", "durum"]).size().unstack(fill_value=0))
    print("Çıktılar:", cikti.resolve())


if __name__ == "__main__":
    main()
