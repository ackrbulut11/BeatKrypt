"""Vurus kesitleri uzerinde kalite kontrol: kotu vuruslari ayiklama.

Neden: hareket artefakti, ektopik (erken/duzensiz) vurus ve yanlis tespit edilen tepeler kisinin
kimligini tasimaz. Bunlari egitime/degerlendirmeye sokarsak model gurultuyu ogrenir ve EER artar.

Uc olcut kullanilir (hepsi kayit icinde, "bu kaydin kendi tipik vurusuna gore" calisir):
  1. RR araligi      : onceki/sonraki vurusla aralik medyandan cok saptiysa at   (rr_mask)
  2. Sablon korelasyonu: vurus, kaydin medyan vurusuna sekil olarak benzemiyorsa at (beat_quality_mask)
  3. Genlik          : tepe-tepe genligi diger vuruslardan cok farkliysa at       (beat_quality_mask)
"""
from __future__ import annotations

import numpy as np

from beatkrypt.preprocess.ecg import bandpass, fix_polarity, segment_beats


def rr_mask(peaks: np.ndarray, tol: float = 0.30) -> np.ndarray:
    """Her R-tepesi icin bool: komsu RR araliklari medyan RR'nin +-tol'u icinde mi?

    Ektopik vurus once kisa sonra uzun (kompanzatuar) aralik uretir; bir tepeyi tutmak icin
    HEM onceki HEM sonraki aralik normal olmali. Ilk/son tepenin yalniz tek komsusu vardir.
    """
    peaks = np.asarray(peaks)
    if len(peaks) < 3:
        return np.zeros(len(peaks), dtype=bool)  # medyan RR anlamli degil -> hepsini at
    rr = np.diff(peaks)
    ok_rr = np.abs(rr / np.median(rr) - 1) <= tol  # her aralik normal mi (uzunluk n-1)
    keep = np.ones(len(peaks), dtype=bool)
    keep[1:] &= ok_rr   # tepenin SOLundaki aralik (rr[i-1])
    keep[:-1] &= ok_rr  # tepenin SAGindaki aralik (rr[i])
    return keep


def beat_quality_mask(beats: np.ndarray, corr_min: float = 0.85, amp_k: float = 3.0):
    """Vurus matrisi (n_beat, n) icin bool maske ve korelasyon dizisi dondurur.

    corr_min : medyan vurusla Pearson korelasyonu bunun altindaysa at.
    amp_k    : tepe-tepe genligi, medyandan amp_k * (olceklenmis MAD) kadar saparsa at.
               MAD = medyan mutlak sapma; ortalama/std'den farki, artefaktli vuruslarin kendisi
               olcuyu bozamaz (robust).
    """
    n = len(beats)
    if n < 3:
        return np.zeros(n, dtype=bool), np.zeros(n)  # sablon cikarmak icin yeterli vurus yok
    template = np.median(beats, axis=0)  # kaydin "tipik" vurusu: uc degerlere dayanikli
    # Pearson korelasyonu: ortalama cikar, normla carp. Sabit (duz) vurus icin payda 0 -> 0 yap.
    b = beats - beats.mean(axis=1, keepdims=True)
    t = template - template.mean()
    denom = np.linalg.norm(b, axis=1) * np.linalg.norm(t)
    corr = np.divide(b @ t, denom, out=np.zeros(n), where=denom > 0)

    ptp = beats.max(axis=1) - beats.min(axis=1)
    med = np.median(ptp)
    mad = 1.4826 * np.median(np.abs(ptp - med))  # 1.4826: normal dagilimda std'ye esitleyen katsayi
    ok_amp = np.abs(ptp - med) <= amp_k * max(mad, 1e-9 * max(med, 1.0))  # mad=0 koruması
    return (corr >= corr_min) & ok_amp, corr


def remove_baseline(beats: np.ndarray, fs: float, pre: float = 0.20, window: tuple[float, float] = (0.10, 0.05)) -> np.ndarray:
    """Her vurusun taban cizgisini sifira ceker.

    Taban cizgisi: R'den `window[0]`..`window[1]` sn ONCE arasindaki ortalama (PR segmenti,
    P dalgasi ile QRS arasindaki duz bolge = izoelektrik cizgi). Bu bolgeyi cikarinca vurus
    gun/cihaz kaynakli DC kaymasindan arinir; R dalgasinin kendisi etkilenmez.
    `pre`, kesitin R'den onceki suresi (segment_beats ile ayni olmali): R, indeks round(pre*fs)'tedir.
    """
    r = int(round(pre * fs))                      # R tepesinin kesit icindeki indeksi
    a, b = r - int(round(window[0] * fs)), r - int(round(window[1] * fs))
    b = max(b, a + 1)                             # dusuk fs'te pencere bos kalmasin (en az 1 ornek)
    base = beats[:, a:b].mean(axis=1, keepdims=True)
    return beats - base


def normalize_beats(
    beats: np.ndarray,
    fs: float,
    method: str = "beat",
    pre: float = 0.20,
    window: tuple[float, float] = (0.10, 0.05),
) -> np.ndarray:
    """Taban cizgisini cikarir, sonra genligi olcekler. Iki yontem (Adim 1.3'te karsilastirilir):

    "beat"   : her vurus kendi std'sine bolunur (z-score). Genlik bilgisini tamamen siler; model
               yalniz SEKLE bakar. Avantaj: farkli gun/cihazdaki kazanc farki etkisiz.
    "record" : tum vuruslar kaydin tek bir olcegine (vurus std'lerinin medyani) bolunur.
               Vurusler arasi goreli genlik korunur; yine de kayitlar arasi kazanc farki silinir.
    """
    if len(beats) == 0:
        return beats.copy()
    x = remove_baseline(beats, fs, pre, window)
    std = x.std(axis=1, keepdims=True)  # vurus basina olcek
    if method == "beat":
        scale = std
    elif method == "record":
        scale = np.median(std)  # kayit basina tek sayi (tum vuruslar icin ayni)
    else:
        raise ValueError(f"bilinmeyen yontem: {method!r} ('beat' veya 'record')")
    return x / np.maximum(scale, 1e-12)  # sifira bolmeyi onle (duz vurus)


def _unit_std(x: np.ndarray) -> np.ndarray:
    """Satir bazinda std'yi 1 yapar (sifira bolme korumali)."""
    return x / np.maximum(x.std(axis=-1, keepdims=True), 1e-12)


def make_windows(beats: np.ndarray, n_beats: int = 1, stride: int | None = None, unit_std: bool = False) -> np.ndarray:
    """Ardisik `n_beats` vurusun MEDYANINI alip "pencere" orneklerine cevirir. Sekil: (n_pencere, n).

    Neden medyan: tek vurus gurultulu; birkac vurusun medyani rastgele gurultuyu bastirir ve
    kisiye ozgu sekli one cikarir (config'teki n_beats ablation'i: 1 / 3 / 5). n_beats=1 vurusun kendisidir.
    stride: pencerelerin kayma adimi. Varsayilan n_beats (ortusmez): ortusen pencereler neredeyse
              ayni ornekleri uretir ve egitim/test setini yapay sisirir.
    unit_std: medyan alinca std < 1 olur ("beat" normalizasyonunda); True ise yeniden 1'e cekilir.
    Not: vuruslar ayiklamadan sonra ardisik olmayabilir (arada elenmis vurus kalmis olabilir);
    medyan bu durumda da kabul edilebilir cunku hepsi ayni kaydin temiz vuruslaridir.
    """
    stride = stride or n_beats
    n = len(beats)
    starts = range(0, n - n_beats + 1, stride)  # son eksik grup atilir
    out = [np.median(beats[s : s + n_beats], axis=0) for s in starts]
    if not out:
        return np.empty((0, beats.shape[1] if beats.ndim == 2 else 0))
    out = np.stack(out)
    return _unit_std(out) if unit_std else out


def make_template(beats: np.ndarray, unit_std: bool = False) -> np.ndarray:
    """Bir kaydin TEK sablonu = tum temiz vuruslarin medyani. Sekil: (n,).

    Kayit (enrollment) aninda kisinin "referans imzasi" olarak saklanir; dogrulamada probe
    vuruslari bu sablonla karsilastirilir. Bos girdide hata verir: sessizce sifir sablon
    uretmek, kimlik dogrulamada sahte eslesmeye yol acar.
    """
    if len(beats) == 0:
        raise ValueError("sablon icin en az 1 temiz vurus gerekli")
    t = np.median(beats, axis=0)
    return _unit_std(t) if unit_std else t


def extract_clean_beats(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: float,
    *,
    pre: float = 0.20,
    post: float = 0.30,
    rr_tol: float = 0.30,
    corr_min: float = 0.85,
    amp_k: float = 3.0,
) -> tuple[np.ndarray, dict]:
    """Ham kayit + R-tepeleri -> temiz vurus matrisi (n_iyi, n) ve ayiklama istatistigi.

    Sira: filtre -> polarite -> RR'ye gore tepe ele -> kes -> sekil/genlige gore vurus ele.
    Istatistik sozlugu, kayit bazinda "kac vurus neden atildi"yi gormek icindir.
    """
    xf, _ = fix_polarity(bandpass(x, fs), fs)  # isaret tutarli sabitlensin (T dalgasi kurali), taban kaymasi gitsin
    keep_rr = rr_mask(peaks, rr_tol)
    good_peaks = np.asarray(peaks)[keep_rr]
    beats = segment_beats(xf, good_peaks, fs, pre, post)  # kenara tasanlar burada duser
    keep_q, _ = beat_quality_mask(beats, corr_min, amp_k)
    clean = beats[keep_q]
    stats = dict(n_peaks=len(peaks), n_after_rr=len(good_peaks), n_segmented=len(beats), n_clean=len(clean))
    return clean, stats
