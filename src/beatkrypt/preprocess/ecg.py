"""Tek kanalli EKG icin filtre, R-tepe tespiti ve vurus kesitleme.

Tum fonksiyonlar `fs` (Hz) alir; Heartprint disi veri setleri de ayni kodu kullanabilir.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt


def resample(x: np.ndarray, fs: float, target_fs: float) -> np.ndarray:
    """Sinyali `fs` Hz'den `target_fs` Hz'e cevirir (ornegin 250 -> 100 Hz).

    Neden resample_poly: once anti-aliasing filtre uygular, sonra seyreltir.
    Filtre olmadan ornek atlamak yuksek frekansli gurultuyu dusuk frekansa katlar (aliasing)
    ve vurus sekli bozulur.
    """
    if fs == target_fs:
        return x.copy()  # ayni hizsa dokunma (yine de kopya don: cagiran yerinde degistirmesin)
    # 100/250 = 2/5 gibi en sade orani bul: resample_poly "x up kat arttir, down kat seyrelt" ister.
    r = Fraction(target_fs / fs).limit_denominator(1000)
    return resample_poly(x, r.numerator, r.denominator)


def rescale_peaks(peaks: np.ndarray, fs: float, target_fs: float, n_new: int) -> np.ndarray:
    """R-tepe indekslerini yeni orneklem hizina tasir (en yakin ornege yuvarlar).

    Neden: tepeleri yuksek hizda (250 Hz) bulmak daha hassas; sonra indeksleri 100 Hz'e olcekleriz.
    `n_new` yeni sinyalin uzunlugu; dizinin disina tasan tepeler atilir.
    """
    p = np.round(np.asarray(peaks) * (target_fs / fs)).astype(int)
    return np.unique(p[(p >= 0) & (p < n_new)])  # unique: iki tepe ayni ornege dusebilir


def bandpass(x: np.ndarray, fs: float, low: float = 0.25, high: float = 40.0, order: int = 4) -> np.ndarray:
    """Sifir fazli Butterworth bant gecirgen (sosfiltfilt). Varsayilan: Heartprint makalesi (0.25-40 Hz, 4. derece)."""
    nyq = fs / 2
    high = min(high, 0.99 * nyq)
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def fix_polarity(x: np.ndarray) -> tuple[np.ndarray, int]:
    """R dalgasi pozitif olacak sekilde isaret dondurur. Donus: (sinyal, +1 veya -1)."""
    s = 1 if np.percentile(x, 99.5) >= abs(np.percentile(x, 0.5)) else -1
    return s * x, s


def detect_rpeaks(
    x: np.ndarray,
    fs: float,
    *,
    min_rr: float = 0.30,
    thr_frac: float = 0.40,
    refine_window: float = 0.08,
) -> np.ndarray:
    """R-tepe konumlarini (ornek indeksi) dondurur.

    Pan-Tompkins tarzi: 5-15 Hz bant -> turev -> kare -> hareketli ortalama -> esik + minimum RR.
    Sonra her aday, 0.25-40 Hz filtrelenmis (polarite duzeltilmis) sinyalde +-refine_window icinde
    en yuksek noktaya cekilir. Girdi ham ya da filtrelenmis olabilir.
    """
    xf = bandpass(x, fs)
    xp, _ = fix_polarity(xf)

    qrs = bandpass(x, fs, 5.0, 15.0, order=2)
    d = np.diff(qrs, prepend=qrs[0])
    env = np.convolve(d**2, np.ones(max(1, int(0.12 * fs))) / max(1, int(0.12 * fs)), mode="same")

    # Esik: tum yerel tepelerin 75. yuzdeligine gore. Tek bir buyuk artefakt esigi yukseltemez
    # (eski surum: env'in 99. yuzdeligi -> artefaktli kayitlarda gercek vurus kaciriliyordu).
    dist = max(1, int(min_rr * fs))
    allp, props = find_peaks(env, height=0, distance=dist)
    if len(allp) == 0:
        return np.array([], dtype=int)
    ref = np.percentile(props["peak_heights"], 75)
    cand = allp[props["peak_heights"] >= thr_frac * ref]

    w = int(refine_window * fs)
    peaks = []
    for c in cand:
        a, b = max(0, c - w), min(len(xp), c + w + 1)
        peaks.append(a + int(np.argmax(xp[a:b])))
    peaks = np.unique(peaks)

    # Cok yakin ikililer kaldiysa (arindirma sonrasi) yuksek olani tut.
    keep = []
    for p in peaks:
        if keep and p - keep[-1] < int(min_rr * fs):
            if xp[p] > xp[keep[-1]]:
                keep[-1] = p
        else:
            keep.append(p)
    return np.array(keep, dtype=int)


def segment_beats(x: np.ndarray, peaks: np.ndarray, fs: float, pre: float = 0.20, post: float = 0.30) -> np.ndarray:
    """Her R-tepesi etrafinda [-pre, +post] sn'lik kesitler (kenara tasanlar atilir). Sekil: (n_beat, n)."""
    a, b = int(round(pre * fs)), int(round(post * fs))
    out = [x[p - a : p + b] for p in peaks if p - a >= 0 and p + b <= len(x)]
    return np.stack(out) if out else np.empty((0, a + b))


def match_peaks(detected: np.ndarray, reference: np.ndarray, tol: int) -> tuple[int, int, int]:
    """Esleme (tol ornek icinde, bire bir). Donus: (TP, FP, FN)."""
    ref = list(reference)
    tp = 0
    for d in detected:
        if not ref:
            break
        j = int(np.argmin(np.abs(np.array(ref) - d)))
        if abs(ref[j] - d) <= tol:
            tp += 1
            ref.pop(j)
    return tp, len(detected) - tp, len(reference) - tp
