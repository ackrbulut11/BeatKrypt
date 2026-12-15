"""Tek kayit icin uctan uca on isleme + vurus onbellegi (cache) okuma/yazma.

Akis (Adim 1): ham sinyal -> R-tepe (ORIJINAL hizda) -> yeniden ornekleme -> filtre/polarite
-> kotu vurus ayiklama -> normalizasyon -> temiz vurus matrisi.

Pencereleme (n_beats) onbellege YAZILMAZ: ucuz bir islem ve ablation'da (1/3/5) degisiyor;
yuklerken make_windows ile yapilir. Boylece her n_beats icin yeniden sinyal islemeye gerek kalmaz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from beatkrypt.preprocess.beats import extract_clean_beats, normalize_beats
from beatkrypt.preprocess.ecg import detect_rpeaks, rescale_peaks, resample

PRE, POST = 0.20, 0.30  # vurus kesiti: R'den 0.2 sn once, 0.3 sn sonra (hiz-bagimsiz, saniye cinsinden)


def process_record(sig: np.ndarray, fs: float, target_fs: float = 100, norm: str = "beat") -> tuple[np.ndarray, dict]:
    """Ham kayit -> (normalize temiz vuruslar (n_iyi, n), istatistik sozlugu)."""
    peaks = detect_rpeaks(sig, fs)  # tepeleri yuksek hizda bul: daha hassas konum
    x = resample(sig, fs, target_fs)  # 250 -> 100 Hz (anti-aliasing filtreli)
    peaks = rescale_peaks(peaks, fs, target_fs, len(x))  # indeksleri yeni hiza tasi
    clean, stats = extract_clean_beats(x, peaks, target_fs, pre=PRE, post=POST)
    return normalize_beats(clean, target_fs, norm, pre=PRE), stats


def save_beats(path: str | Path, beats: np.ndarray, meta: dict, fs: float, norm: str) -> None:
    """Tum kayitlarin vuruslarini tek .npz'ye yazar.

    beats : (N, n) float32      meta : vurus basina dizi(ler): record_id, uid, session ...
    float32: yarim yer, model icin yeterli hassasiyet.
    """
    np.savez_compressed(path, beats=beats.astype(np.float32), fs=fs, norm=norm, pre=PRE, post=POST,
                        **{k: np.asarray(v) for k, v in meta.items()})


def load_beats(path: str | Path) -> dict:
    """save_beats ile yazilan dosyayi sozluk olarak okur (pickle gerektirmez)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
