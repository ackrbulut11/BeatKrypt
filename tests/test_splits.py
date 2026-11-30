"""Split sizinti testleri. Calistirma (repo kokunden):  python -m unittest discover -s tests -v

Gercek envanter ve split dosyasi yoksa testler atlanir (data/ git disinda).
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from beatkrypt.data.inventory import load_inventory  # noqa: E402
from beatkrypt.splits.make import N_FOLDS, get_roles, make_splits, validate_splits  # noqa: E402

INV = ROOT / "data" / "processed" / "inventory.csv"
SPLIT = ROOT / "configs" / "splits_v1.csv"


@unittest.skipUnless(INV.exists() and SPLIT.exists(), "envanter/split dosyasi yok")
class TestSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inv = load_inventory(INV)
        cls.splits = pd.read_csv(SPLIT, dtype={"uid": str, "record_id": str})

    def test_validate_passes(self):
        validate_splits(self.splits)

    def test_frozen_file_matches_regeneration(self):
        fresh = make_splits(self.inv, ROOT / "data")
        a = fresh.fillna("").astype(str).reset_index(drop=True)
        b = self.splits[fresh.columns].fillna("").astype(str).reset_index(drop=True)
        # cv_fold CSV'de float yazilabilir (1.0); sayisal karsilastir
        a["cv_fold"] = pd.to_numeric(a["cv_fold"], errors="coerce")
        b["cv_fold"] = pd.to_numeric(b["cv_fold"], errors="coerce")
        pd.testing.assert_frame_equal(a, b)

    def test_duplicates_excluded(self):
        """Kopya satirlar tutulan kopyayla ayni record_id'yi tasir; bu yuzden sayi ve benzersizlikle dogrula."""
        full = load_inventory(INV, include_duplicates=True)
        self.assertEqual(len(self.splits), int((~full.is_duplicate).sum()))
        self.assertFalse(self.splits.duplicated(["dataset", "record_id"]).any())

    def test_every_run_has_disjoint_subjects(self):
        h = self.splits[self.splits.dataset == "heartprint"]
        for k in range(N_FOLDS):
            r = get_roles(self.splits, k)[h.index]
            tr, va, te = (set(h.loc[r == x, "uid"]) for x in ("train", "val", "test"))
            self.assertFalse(tr & va)
            self.assertFalse(tr & te)
            self.assertFalse(va & te)

    def test_external_sets_never_train(self):
        ext = self.splits[self.splits.dataset.isin(["ecgid", "cybhi"])]
        for k in range(N_FOLDS):
            self.assertTrue((get_roles(self.splits, k)[ext.index] == "test").all())

    def test_ptbxl_patients_in_one_group(self):
        p = self.splits[self.splits.dataset == "ptbxl"]
        self.assertTrue((p.groupby("uid").group.nunique() == 1).all())


if __name__ == "__main__":
    unittest.main()
