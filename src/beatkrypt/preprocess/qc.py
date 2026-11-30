"""R-tepe dedektoru icin kalite kontrol / dogrulama (Heartprint).

Referans: cihazin dosya sonuna ekledigi R-tepe konumlari. Bu referans KESIN DOGRU DEGILDIR:
  - gercek tepeden dosya basina sabit bir ofsetle (~3 ornek, bazen ~11) sapabilir,
  - bazi kayitlarda sahte/fazla tepe icerir (ornegin 19 yerine 41-53).
Bu yuzden metrik, dosya basina sabit ofseti duzelterek hesaplanir ve cihazdan bagimsiz bir
tutarlilik olcusu (RR araliklarinin medyana yakinligi) ile birlikte raporlanir.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from beatkrypt.data.loaders import HEARTPRINT_FS, load_heartprint
from beatkrypt.preprocess.ecg import detect_rpeaks, match_peaks


def rr_consistency(peaks: np.ndarray, tol: float = 0.2) -> float:
    """RR araliklarinin medyanin +-tol'u icinde kalan orani (0-1). Duzensiz/guruultulu kayitta duser."""
    rr = np.diff(peaks)
    if len(rr) < 3:
        return 0.0
    return float(np.mean(np.abs(rr / np.median(rr) - 1) <= tol))


def evaluate_heartprint_rpeaks(paths, raw_root: str | Path = "data/raw", tol: int = 8, **detector_kw) -> pd.DataFrame:
    """Her kayit icin: cihaz/dedektor tepe sayisi, TP/FP/FN (ofset duzeltmeli), RR tutarliligi, nabiz."""
    raw_root = Path(raw_root)
    rows = []
    for p in paths:
        sig, dev = load_heartprint(raw_root / str(p).replace("\\", "/"))
        det = detect_rpeaks(sig, HEARTPRINT_FS, **detector_kw)
        near = [dev[np.argmin(abs(dev - d))] - d for d in det] if len(dev) and len(det) else []
        near = [o for o in near if abs(o) <= 25]
        off = int(np.median(near)) if near else 0
        tp, fp, fn = match_peaks(det, dev - off, tol=tol)
        rr = np.diff(det)
        rows.append(dict(path=str(p), n_dev=len(dev), n_det=len(det), tp=tp, fp=fp, fn=fn, offset=off,
                         rr_cons=rr_consistency(det), hr_bpm=60 * HEARTPRINT_FS / np.median(rr) if len(rr) else np.nan))
    return pd.DataFrame(rows)


def summarize_rpeak_eval(r: pd.DataFrame) -> dict:
    return dict(
        records=len(r),
        sensitivity=r.tp.sum() / (r.tp.sum() + r.fn.sum()),
        precision=r.tp.sum() / (r.tp.sum() + r.fp.sum()),
        files_over_2_errors=int(((r.fp + r.fn) > 2).sum()),
        mean_rr_consistency=float(r.rr_cons.mean()),
        files_rr_cons_below_0_8=int((r.rr_cons < 0.8).sum()),
        median_hr_bpm=float(r.hr_bpm.median()),
    )
