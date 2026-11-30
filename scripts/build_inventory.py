"""Envanter tablosunu uretir: data/processed/inventory.csv ve results/inventory_summary.csv

Calistirma (repo kokunden):  python scripts/build_inventory.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beatkrypt.data.inventory import build_inventory  # noqa: E402


def main():
    data_dir = ROOT / "data"
    inv = build_inventory(data_dir)
    out = data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out / "inventory.csv", index=False)

    n_dup = inv.groupby("dataset")["is_duplicate"].sum()
    inv = inv[~inv["is_duplicate"]]  # ozet: tekrar eden kopyalar haric
    per_subj = inv.groupby(["dataset", "uid"]).agg(
        n_rec=("record_id", "count"), n_sess=("session", "nunique"), span=("days_since_first", "max")
    )
    summ = per_subj.groupby("dataset").agg(
        subjects=("n_rec", "size"),
        median_rec_per_subject=("n_rec", "median"),
        subjects_with_2plus_sessions=("n_sess", lambda s: int((s >= 2).sum())),
        max_span_days=("span", "max"),
    )
    summ.insert(0, "records", inv.groupby("dataset").size())
    summ["duplicates_excluded"] = n_dup
    summ["fs"] = inv.groupby("dataset")["fs"].first()
    summ["duration_s"] = inv.groupby("dataset")["duration_s"].median()
    (ROOT / "results").mkdir(exist_ok=True)
    summ.to_csv(ROOT / "results" / "inventory_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
