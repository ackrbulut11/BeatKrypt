"""Heartprint icin temiz, normalize vurus onbellegini uretir.

Cikti (data/processed/beats/ altinda; git disinda):
    heartprint_fs<HIZ>_<NORM>.npz   tum temiz vuruslar + record_id/uid/session
    heartprint_fs<HIZ>_<NORM>_stats.csv   kayit basina vurus sayilari (kac vurus neden atildi)

Calistirma (repo kokunden):  python scripts/build_beats.py [--fs 100] [--norm beat]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from tqdm import tqdm  # noqa: E402

from beatkrypt.data.inventory import load_inventory  # noqa: E402
from beatkrypt.data.loaders import HEARTPRINT_FS, load_heartprint  # noqa: E402
from beatkrypt.preprocess.pipeline import process_record, save_beats  # noqa: E402

MIN_BEATS = 5  # bunun altinda temiz vurusu kalan kayit "dusuk kalite" isaretlenir (silinmez)


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs", type=float, default=cfg["target_fs"], help="hedef orneklem hizi (Hz)")
    ap.add_argument("--norm", choices=["beat", "record"], default="beat", help="genlik normalizasyonu")
    args = ap.parse_args()

    inv = load_inventory(ROOT / "data" / "processed" / "inventory.csv")  # kopya kayitlar disarida
    hp = inv[inv.dataset == "heartprint"].reset_index(drop=True)

    all_beats, rec_ids, uids, sessions, rows = [], [], [], [], []
    for r in tqdm(hp.itertuples(), total=len(hp), desc="Heartprint"):
        sig, _ = load_heartprint(ROOT / "data" / "raw" / str(r.path).replace("\\", "/"))
        beats, st = process_record(sig, HEARTPRINT_FS, args.fs, args.norm)
        all_beats.append(beats)
        # Her vurus icin kimlik bilgisi: sonra "bu vurus kimin, hangi oturum" diye bakabilmek icin.
        rec_ids += [r.record_id] * len(beats)
        uids += [r.uid] * len(beats)
        sessions += [r.session] * len(beats)
        rows.append(dict(record_id=r.record_id, uid=r.uid, session=r.session, **st, low_quality=len(beats) < MIN_BEATS))

    beats = np.concatenate(all_beats)
    out = ROOT / "data" / "processed" / "beats"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"heartprint_fs{int(args.fs)}_{args.norm}"
    save_beats(out / f"{stem}.npz", beats, dict(record_id=rec_ids, uid=uids, session=sessions), args.fs, args.norm)
    stats = pd.DataFrame(rows)
    stats.to_csv(out / f"{stem}_stats.csv", index=False)

    print(f"{len(stats)} kayit, {len(beats)} temiz vurus, vurus uzunlugu {beats.shape[1]} ornek")
    print(f"ortalama vurus/kayit: {stats.n_clean.mean():.1f} (min {stats.n_clean.min()}, max {stats.n_clean.max()})")
    print(f"dusuk kalite kayit (<{MIN_BEATS} vurus): {int(stats.low_quality.sum())}")
    print(f"kisi sayisi: {stats.uid.nunique()}  ->  {out / (stem + '.npz')}")


if __name__ == "__main__":
    main()
