"""Kisi-ayrik, sizintisiz veri bolmeleri (split v1).

Roller:
    ptbxl      : PTB-XL'in resmi strat_fold'u (hasta bazli). 1-8 train, 9 val, 10 test.
    heartprint : 5 parcali, KISI bazli capraz dogrulama. Her kisiye bir cv_fold (0-4) atanir.
                 Tur k icin: test = cv_fold==k, val = cv_fold==(k+1)%5, train = geri kalan.
                 cv_fold=-1: tek oturumlu kisiler (enroll+probe kurulamaz); her turda train.
    ecgid,cybhi: yalnizca test (egitime/dogrulamaya hic girmez).

Cikti sutunlari (kayit basina bir satir; birebir kopyalar zaten dislanmistir):
    dataset, uid, record_id, group, cv_fold, eval_role

    group     : ptbxl -> train|val|test ; heartprint -> cv ; ecgid/cybhi -> test
    cv_fold   : sadece heartprint (0-4, -1) ; digerlerinde bos
    eval_role : degerlendirme protokolu (kisi val/test ise anlamli)
                enroll | probe_S2 | probe_S3L | probe_S3R | probe_sameday | probe_crossday | probe_later
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

N_FOLDS = 5
SEED = 42
PTBXL_GROUP = {**{f: "train" for f in range(1, 9)}, 9: "val", 10: "test"}


# --------------------------------------------------------------------------- yardimcilar
def _assign_heartprint_folds(hp: pd.DataFrame, seed: int, n_folds: int) -> pd.Series:
    """Heartprint kisilerine cv_fold atar; S3L/S3R varligina gore katmanli, round-robin."""
    per = hp.groupby("uid").agg(n_sess=("session", "nunique"),
                                has_l=("session", lambda s: (s == "S3L").any()),
                                has_r=("session", lambda s: (s == "S3R").any()))
    folds = pd.Series(-1, index=per.index, dtype=int)
    testable = per[per.n_sess >= 2]
    rng = np.random.default_rng(seed)
    for _, grp in testable.groupby(["has_l", "has_r"]):
        ids = np.array(sorted(grp.index))
        rng.shuffle(ids)
        for i, uid in enumerate(ids):
            folds[uid] = i % n_folds
    return folds


def _ecgid_eval_roles(df: pd.DataFrame) -> pd.Series:
    rec_no = df["record_id"].str.extract(r"rec_(\d+)")[0].astype(int)
    order = df.assign(_n=rec_no, _d=pd.to_datetime(df["session_date"])).sort_values(["uid", "_d", "_n"])
    first = order.groupby("uid").head(1)
    enroll_date = first.set_index("uid")["_d"]
    role = pd.Series("", index=df.index)
    role[first.index] = "enroll"
    rest = order.drop(first.index)
    same = rest["_d"].values == rest["uid"].map(enroll_date).values
    role[rest.index] = np.where(same, "probe_sameday", "probe_crossday")
    return role


def _ptbxl_eval_roles(df: pd.DataFrame) -> pd.Series:
    """Her hastanin en erken kaydi enroll, sonrakiler probe_later (yalniz val/test'te kullanilir)."""
    d = pd.to_datetime(df["session_date"])
    order = df.assign(_d=d, _e=df["record_id"].astype(int)).sort_values(["uid", "_d", "_e"])
    first = order.groupby("uid").head(1).index
    role = pd.Series("probe_later", index=df.index)
    role[first] = "enroll"
    return role


# --------------------------------------------------------------------------- ana fonksiyon
def make_splits(inv: pd.DataFrame, data_dir: str | Path = "data", seed: int = SEED, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """inv: load_inventory() ciktisi (kopyalar dislanmis olmali)."""
    assert not inv["is_duplicate"].any(), "Envanterde kopya kayitlar var; load_inventory() kullanin."
    parts = []

    # PTB-XL
    p = inv[inv.dataset == "ptbxl"].copy()
    folds = pd.read_csv(Path(data_dir) / "ptbxl_database.csv", usecols=["ecg_id", "strat_fold"]).set_index("ecg_id")["strat_fold"]
    p["group"] = p["record_id"].astype(int).map(folds).map(PTBXL_GROUP)
    p["cv_fold"] = np.nan
    p["eval_role"] = ""
    vt = p[p.group.isin(["val", "test"])]
    p.loc[vt.index, "eval_role"] = _ptbxl_eval_roles(vt)
    parts.append(p)

    # Heartprint
    h = inv[inv.dataset == "heartprint"].copy()
    h["group"] = "cv"
    h["cv_fold"] = h["uid"].map(_assign_heartprint_folds(h, seed, n_folds))
    h["eval_role"] = np.where(h.session == "S1", "enroll", "probe_" + h.session)
    parts.append(h)

    # ECG-ID (yalniz test)
    e = inv[inv.dataset == "ecgid"].copy()
    e["group"], e["cv_fold"] = "test", np.nan
    e["eval_role"] = _ecgid_eval_roles(e)
    parts.append(e)

    # CYBHi (yalniz test)
    c = inv[inv.dataset == "cybhi"].copy()
    c["group"], c["cv_fold"] = "test", np.nan
    c["eval_role"] = np.where(c.session == "S1", "enroll", "probe_" + c.session)
    parts.append(c)

    out = pd.concat(parts, ignore_index=True)
    return out[["dataset", "uid", "record_id", "group", "cv_fold", "eval_role"]]


def get_roles(splits: pd.DataFrame, fold: int, n_folds: int = N_FOLDS) -> pd.Series:
    """Heartprint tur `fold` icin her kayda train|val|test rolu verir; diger veri setleri sabit grubuyla."""
    role = splits["group"].copy()
    hp = splits["dataset"] == "heartprint"
    cv = splits.loc[hp, "cv_fold"]
    role.loc[hp] = np.where(cv == fold, "test", np.where(cv == (fold + 1) % n_folds, "val", "train"))
    return role


# --------------------------------------------------------------------------- dogrulama
def validate_splits(splits: pd.DataFrame, n_folds: int = N_FOLDS) -> None:
    """Sizinti kontrolleri; ihlalde AssertionError firlatir."""
    assert not splits.duplicated(["dataset", "record_id"]).any(), "tekrar eden kayit"

    # PTB-XL: bir hasta tek grupta
    p = splits[splits.dataset == "ptbxl"]
    assert (p.groupby("uid").group.nunique() == 1).all(), "PTB-XL: hasta birden fazla grupta"
    assert p.group.isin(["train", "val", "test"]).all()

    # ECG-ID ve CYBHi sadece test
    assert (splits[splits.dataset.isin(["ecgid", "cybhi"])].group == "test").all(), "ecgid/cybhi test disinda"

    # Heartprint: kisi tek fold; her testable kisi tam bir kez test; her turda kumeler ayrik
    h = splits[splits.dataset == "heartprint"]
    assert (h.groupby("uid").cv_fold.nunique() == 1).all(), "Heartprint: kisi birden fazla fold'da"
    subj = h.groupby("uid").cv_fold.first()
    assert subj.isin(list(range(n_folds)) + [-1]).all()
    for k in range(n_folds):
        roles = get_roles(splits, k, n_folds)
        hr = roles[h.index]
        sets = {r: set(h.loc[hr == r, "uid"]) for r in ("train", "val", "test")}
        assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"]), f"tur {k}: kume cakismasi"
        assert sets["test"], f"tur {k}: bos test"
        # test ve val kisilerinde enroll ve probe olmali
        for r in ("val", "test"):
            sub = h[hr == r]
            has = sub.groupby("uid").eval_role.agg(lambda s: ("enroll" in set(s)) and any(x.startswith("probe") for x in s))
            assert has.all(), f"tur {k}: {r} kisisinde enroll/probe eksik"
    tested = pd.concat([pd.Series(sorted(set(h.loc[get_roles(splits, k, n_folds)[h.index] == "test", "uid"])), dtype=str) for k in range(n_folds)])
    assert tested.is_unique, "bir kisi birden fazla turda test"
    assert set(tested) == set(subj[subj >= 0].index), "testable her kisi bir turda test olmali"
