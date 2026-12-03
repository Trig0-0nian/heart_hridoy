"""Labels, recordings, and the leak-free child-level split."""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C

AGE_ORDER = {"Neonate": 0, "Infant": 1, "Child": 2, "Adolescent": 3, "Young Adult": 4}


def load_meta(data_dir=C.DATA_DIR):
    csv = os.path.join(data_dir, "training_data.csv")
    meta = pd.read_csv(csv)
    # some CirCor column names end with ":" (e.g. "Recording locations:")
    meta.columns = [c.strip().rstrip(":").strip() for c in meta.columns]
    meta["Patient ID"] = meta["Patient ID"].astype(int)
    assert meta["Patient ID"].is_unique
    return meta


def site_label(murmur, murmur_locations, location):
    """A child with a murmur is positive only at the sites where the expert heard it."""
    if murmur == "Present":
        return "Present" if location in str(murmur_locations).split("+") else "Absent_at_site"
    return murmur


def load_recordings(meta, data_dir=C.DATA_DIR):
    wav_dir = os.path.join(data_dir, "training_data")
    files = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))
    by_id = meta.set_index("Patient ID")
    rows = []
    for f in files:
        stem = os.path.basename(f)[:-4].split("_")
        pid, loc = int(stem[0]), stem[1]
        p = by_id.loc[pid]
        rows.append({"file": os.path.relpath(f, data_dir), "patient_id": pid, "location": loc,
                     "patient_murmur": p["Murmur"],
                     "site_murmur": site_label(p["Murmur"], p["Murmur locations"], loc),
                     "outcome": p["Outcome"]})
    return pd.DataFrame(rows)


def link_groups(meta):
    """Children who joined both campaigns have a second ID ("Additional ID"); keep them together."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pid, extra in zip(meta["Patient ID"], meta["Additional ID"]):
        a = find(int(pid))
        if pd.notna(extra):
            b = find(int(float(extra)))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return meta["Patient ID"].map(lambda x: find(int(x)))


def make_split(meta, seed=C.SEED):
    """Lock TEST_FRACTION of child groups as test, then N_CV_FOLDS folds inside train.
    Stratified on Murmur x Outcome so every part has the same label mix."""
    meta = meta.copy()
    meta["group"] = link_groups(meta)
    strata = (meta["Murmur"].astype(str) + "|" + meta["Outcome"].astype(str)).values
    groups = meta["group"].values
    outer = StratifiedGroupKFold(n_splits=int(round(1 / C.TEST_FRACTION)), shuffle=True, random_state=seed)
    train_pos, test_pos = next(outer.split(np.zeros(len(meta)), strata, groups))
    meta["split"] = "train"
    meta.iloc[test_pos, meta.columns.get_loc("split")] = "test"
    meta["cv_fold"] = -1
    inner = StratifiedGroupKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(inner.split(np.zeros(len(train_pos)), strata[train_pos], groups[train_pos])):
        meta.iloc[train_pos[val], meta.columns.get_loc("cv_fold")] = k
    check_split(meta)
    return meta


def check_split(meta):
    tr = set(meta.loc[meta.split == "train", "group"])
    te = set(meta.loc[meta.split == "test", "group"])
    assert not tr & te, "a child is in both train and test"
    for k in range(C.N_CV_FOLDS):
        a = set(meta.loc[meta.cv_fold == k, "group"])
        b = set(meta.loc[(meta.split == "train") & (meta.cv_fold != k), "group"])
        assert not a & b, f"a child leaks across CV fold {k}"


def attach_split(meta, split_csv):
    """Use the committed split file (so results do not depend on the scikit-learn version)."""
    s = pd.read_csv(split_csv)[["Patient ID", "group", "split", "cv_fold"]]
    out = meta.merge(s, on="Patient ID", how="left", validate="one_to_one")
    assert out["split"].notna().all(), "split file does not cover every child"
    check_split(out)
    return out
