"""Dort veri setini tek ortak sema ile envanterler (her satir = bir EKG kaydi).

Cikti sutunlari:
    dataset         : ptbxl | heartprint | ecgid | cybhi
    subject_id      : veri seti icinde kisi kodu (str)
    uid             : "<dataset>:<subject_id>"  -> veri setleri arasi benzersiz kisi anahtari
    record_id       : kayit adi
    session         : oturum etiketi (veri setine ozgu, asagiya bak)
    session_date    : kaydin tarihi (YYYY-MM-DD) ya da bos
    days_since_first: ayni kisinin ilk kaydindan bu yana gecen gun
    fs, n_samples, duration_s, lead, n_channels, path
    age, sex        : varsa

Oturum tanimlari:
    heartprint : klasor adi (Islam et al., Data 2022, 7(10), 141'e gore):
                 S1, S2 = dinlenme kosulu, kisa aralik (S2 ortalama ~47.5 gun sonra). Makale: S2'de bir
                 kisim kisi ayrica "kitaptan okurken" olculdu (amac: konusma gibi aktivitelerin etkisi;
                 sesli olup olmadigi belirtilmemis); bu kayitlar klasorde ayrilmamis.
                 S3R = makaleye gore OKUMA kosulu; S3L = ilk oturumdan UZUN ARALIKLI (1-10 yil) kayitlar
                 (kosul makalede acikca belirtilmemis).
                 Her dosya 7500 satir: ilk 3747 satir sinyal (250 Hz, 15 sn), kalani cihazin ekledigi
                 bilgi (R-tepe konumlari ve sifirlar); sinyal olarak kullanilmaz.
    ecgid      : kayit tarihi (ayni gun = ayni oturum)
    cybhi      : sadece uzun donem alt kumesi; kisinin tarih siralamasina gore S1, S2
    ptbxl      : kayit tarihi
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

COLUMNS = [
    "dataset", "subject_id", "uid", "record_id", "session", "session_date",
    "days_since_first", "fs", "n_samples", "duration_s", "lead", "n_channels",
    "age", "sex", "is_duplicate", "path",
]


HEARTPRINT_SIGNAL_SAMPLES = 3747  # makale: kayit basina tam 3747 ornek; sonrasi cihaz bilgisi


def _count_lines(path: Path, skip_comment: bool = False) -> int:
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if skip_comment and line.startswith(b"#"):
                continue
            if line.strip():
                n += 1
    return n


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "is_duplicate" not in df:
        df["is_duplicate"] = False
    df["uid"] = df["dataset"] + ":" + df["subject_id"].astype(str)
    d = pd.to_datetime(df["session_date"], errors="coerce")
    df["days_since_first"] = (d - d.groupby(df["uid"]).transform("min")).dt.days
    df["duration_s"] = (df["n_samples"] / df["fs"]).round(2)
    return df[COLUMNS]


def _heartprint_date(name: str) -> str | None:
    """Dosya adlari YYYYMMDD_... ya da (bazi kayitlarda) DDMMYYYY_... biciminde."""
    m = re.match(r"(\d{2})(\d{2})(\d{2})(\d{2})_", name)
    if not m:
        return None
    a, b, c, d = m[1], m[2], m[3], m[4]
    if 2000 <= int(a + b) <= 2030 and 1 <= int(c) <= 12 and 1 <= int(d) <= 31:  # YYYYMMDD
        return f"{a}{b}-{c}-{d}"
    return f"{c}{d}-{b}-{a}"  # DDMMYYYY


def heartprint(root: Path) -> pd.DataFrame:
    base = root / "heartprint" / "Heartprint"
    meta = pd.read_excel(root / "heartprint_rar" / "Heartprint Metadata.xlsx", sheet_name="MetaData", dtype={"ID": str})
    meta = meta.set_index("ID")
    rows = []
    for sess_dir in sorted(base.glob("Session-*")):
        sess = "S" + sess_dir.name.split("-", 1)[1]
        for f in sorted(sess_dir.glob("*/*.txt")):
            sid = f.parent.name
            rows.append(dict(
                dataset="heartprint", subject_id=sid, record_id=f"{sid}/{f.stem}", session=sess,
                session_date=_heartprint_date(f.name),
                fs=250, n_samples=HEARTPRINT_SIGNAL_SAMPLES, lead="single", n_channels=1,
                age=meta["Age_at (S1)"].get(sid), sex=meta["Gender"].get(sid),
                path=str(f.relative_to(root)),
            ))
    df = pd.DataFrame(rows)
    # Ayni dosya birden fazla oturum klasorunde bulunuyor (S3L/S3R, bazen S1/S2). Icerikleri
    # birebir ayni oldugu dogrulandi (md5); ilk gorunum korunur, digerleri is_duplicate=True.
    df["is_duplicate"] = df.duplicated("record_id", keep="first")
    return _finish(df)


def ecgid(root: Path) -> pd.DataFrame:
    base = root / "ecgiddb" / "ecg-id-database-1.0.0"
    rows = []
    for hea in sorted(base.glob("Person_*/rec_*.hea"), key=lambda p: (p.parent.name, int(p.stem.split("_")[1]))):
        text = hea.read_text(encoding="utf-8", errors="replace")
        first = text.splitlines()[0].split()
        n_ch, fs, n = int(first[1]), int(first[2]), int(first[3])
        date = re.search(r"# ECG date:\s*(\d{2})\.(\d{2})\.(\d{4})", text)
        age = re.search(r"# Age:\s*(\d+)", text)
        sex = re.search(r"# Sex:\s*(\w+)", text)
        rows.append(dict(
            dataset="ecgid", subject_id=hea.parent.name.split("_")[1], record_id=f"{hea.parent.name.split('_')[1]}/{hea.stem}",
            session=None, session_date=f"{date[3]}-{date[2]}-{date[1]}" if date else None,
            fs=fs, n_samples=n, lead="I", n_channels=n_ch,
            age=int(age[1]) if age else None, sex=sex[1] if sex else None,
            path=str(hea.with_suffix("").relative_to(root)),
        ))
    df = pd.DataFrame(rows)
    df["session"] = df["session_date"]  # ayni gun = ayni oturum
    return _finish(df)


def cybhi(root: Path) -> pd.DataFrame:
    base = root / "cybhi" / "CYBHi" / "data" / "long-term"
    rows = []
    for f in sorted(base.glob("*.txt")):
        date_s, subj, *_ = f.stem.split("-")
        hdr = {}
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.startswith("#"):
                    break
                if ":" in line:
                    k, v = line[1:].split(":", 1)
                    hdr[k.strip()] = v.strip()
        rows.append(dict(
            dataset="cybhi", subject_id=subj, record_id=f.stem, session=None,
            session_date=f"{date_s[:4]}-{date_s[4:6]}-{date_s[6:]}",
            fs=int(hdr["SamplingFrequency"]), n_samples=_count_lines(f, skip_comment=True),
            lead="single", n_channels=1, age=None, sex=None, path=str(f.relative_to(root)),
        ))
    df = pd.DataFrame(rows)
    order = df.groupby("subject_id")["session_date"].rank(method="dense").astype(int)
    df["session"] = "S" + order.astype(str)
    return _finish(df)


def ptbxl(data_dir: Path) -> pd.DataFrame:
    """PTB-XL; data_dir = proje 'data/' klasoru (ptbxl_database.csv + records100 burada)."""
    csv = pd.read_csv(data_dir / "ptbxl_database.csv")
    df = pd.DataFrame(dict(
        dataset="ptbxl",
        subject_id=csv["patient_id"].astype(int).astype(str),
        record_id=csv["ecg_id"].astype(str),
        session_date=pd.to_datetime(csv["recording_date"], errors="coerce").dt.strftime("%Y-%m-%d"),
        fs=100, n_samples=1000, lead="I", n_channels=12,
        age=csv["age"], sex=csv["sex"].map({0: "female", 1: "male"}),
        path=csv["filename_lr"],
    ))
    df["session"] = df["session_date"]
    return _finish(df)


def load_inventory(path: str | Path = "data/processed/inventory.csv", include_duplicates: bool = False) -> pd.DataFrame:
    """Envanteri okur. Karar geregi birebir kopya kayitlar (is_duplicate) varsayilan olarak dislanir."""
    df = pd.read_csv(path, dtype={"subject_id": str})
    if not include_duplicates:
        df = df[~df["is_duplicate"]].reset_index(drop=True)
    return df


def summarize(inv: pd.DataFrame) -> pd.DataFrame:
    """Veri seti basina ozet tablo (is_duplicate kayitlari haric tutulur)."""
    n_dup = inv.groupby("dataset")["is_duplicate"].sum()
    inv = inv[~inv["is_duplicate"]]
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
    return summ


def build_inventory(data_dir: str | Path = "data") -> pd.DataFrame:
    data_dir = Path(data_dir)
    raw = data_dir / "raw"
    parts = [ptbxl(data_dir), heartprint(raw), ecgid(raw), cybhi(raw)]
    return pd.concat(parts, ignore_index=True)
