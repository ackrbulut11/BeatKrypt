"""Envanter tablosunu uretir: data/processed/inventory.csv ve results/inventory_summary.csv

Calistirma (repo kokunden):  python scripts/build_inventory.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beatkrypt.data.inventory import build_inventory, summarize  # noqa: E402


def main():
    data_dir = ROOT / "data"
    inv = build_inventory(data_dir)
    out = data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out / "inventory.csv", index=False)

    summ = summarize(inv)
    (ROOT / "results").mkdir(exist_ok=True)
    summ.to_csv(ROOT / "results" / "inventory_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
