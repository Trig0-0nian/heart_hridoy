"""Hand-made features for the baseline model, in the spirit of the official PhysioNet 2022
example classifier: demographics plus simple statistics of each site's recording."""
import numpy as np
import pandas as pd
from scipy import signal, stats

from . import config as C
from .data import AGE_ORDER

BANDS = [(25, 75), (75, 150), (150, 300), (300, 600), (600, 1000)]


def recording_features(x):
    f, p = signal.welch(x - x.mean(), fs=C.SR, nperseg=512)
    total = p[(f >= 25) & (f < 1000)].sum() + 1e-20
    feats = {"mean": float(np.mean(x)), "var": float(np.var(x)), "skew": float(stats.skew(x))}
    for lo, hi in BANDS:
        feats[f"band_{lo}_{hi}"] = float(p[(f >= lo) & (f < hi)].sum() / total)
    return feats


def patient_table(meta, rec_feats):
    """One row per child: demographics + per-site features (missing site -> NaN)."""
    rows = []
    feat_cols = [c for c in rec_feats.columns if c not in ("patient_id", "location")]
    by_pid = {pid: g for pid, g in rec_feats.groupby("patient_id")}
    for _, m in meta.iterrows():
        r = {"Patient ID": m["Patient ID"],
             "age": AGE_ORDER.get(m["Age"], np.nan),
             "female": float(m["Sex"] == "Female"),
             "height": m["Height"], "weight": m["Weight"],
             "pregnant": float(bool(m["Pregnancy status"]) if pd.notna(m["Pregnancy status"]) else 0)}
        g = by_pid.get(m["Patient ID"])
        for site in C.SITES:
            sub = g[g.location == site] if g is not None else None
            r[f"{site}_present"] = float(sub is not None and len(sub) > 0)
            for c in feat_cols:
                r[f"{site}_{c}"] = float(sub[c].mean()) if sub is not None and len(sub) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
