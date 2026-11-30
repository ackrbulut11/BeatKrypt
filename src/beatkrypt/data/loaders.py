"""Ham sinyal okuyucular (su an: Heartprint)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

HEARTPRINT_FS = 250
HEARTPRINT_N = 3747  # makale: kayit basina tam 3747 ornek


def load_heartprint(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Heartprint kaydini okur.

    Donus:
        signal       : ilk 3747 ornek (mV), float64
        device_peaks : dosya sonuna cihazin ekledigi R-tepe konumlari (ornek indeksi, artan).
                       Bagimsiz bir REFERANS olarak kullanilir; kesin dogru kabul edilmez
                       (gercek tepe cihaz indeksinden yaklasik 3 ornek once).
    """
    v = np.loadtxt(path)
    sig = v[:HEARTPRINT_N].astype(float)
    tail = v[HEARTPRINT_N:]
    tail = tail[tail > 0]
    # Ekin basindaki artan dizi R-tepe konumlaridir; sonraki degerler baska bilgi olabilir.
    peaks = []
    for t in tail:
        if t >= HEARTPRINT_N or (peaks and t <= peaks[-1]):
            break
        peaks.append(int(t))
    return sig, np.array(peaks, dtype=int)
