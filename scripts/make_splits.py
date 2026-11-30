"""Split dosyasini uretir: configs/splits_v1.csv (git'te takip edilir).

On kosul: python scripts/build_inventory.py calismis olmali.
Calistirma (repo kokunden):  python scripts/make_splits.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from beatkrypt.data.inventory import load_inventory  # noqa: E402
from beatkrypt.splits.make import N_FOLDS, get_roles, make_splits, validate_splits  # noqa: E402


def main():
    inv = load_inventory(ROOT / "data" / "processed" / "inventory.csv")
    splits = make_splits(inv, ROOT / "data")
    validate_splits(splits)
    out = ROOT / "configs" / "splits_v1.csv"
    splits.to_csv(out, index=False)
    print(f"yazildi: {out}  ({len(splits)} kayit)\n")

    print("Grup bazinda kayit / kisi:")
    print(splits.groupby(["dataset", "group"]).agg(kayit=("record_id", "count"), kisi=("uid", "nunique")).to_string())

    print("\nHeartprint turlari (kisi sayilari):")
    h = splits[splits.dataset == "heartprint"]
    rows = []
    for k in range(N_FOLDS):
        r = get_roles(splits, k)[h.index]
        rows.append({"tur": k, **{x: h.loc[r == x, "uid"].nunique() for x in ("train", "val", "test")}})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nTek oturumlu (her turda train) kisi:", int((h.groupby("uid").cv_fold.first() == -1).sum()))


if __name__ == "__main__":
    main()
