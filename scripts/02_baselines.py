"""Step 2: the baseline every number has to beat. A random forest on demographics plus simple
per-site signal statistics (the same idea as the official PhysioNet 2022 example classifier),
cross-validated on the same folds as the CNN. Test children are not touched here.

    python scripts/02_baselines.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, metrics  # noqa: E402

meta = pd.read_csv(ROOT / "cache" / "meta.csv")
feats = pd.read_csv(ROOT / "cache" / "patient_features.csv")
df = meta[["Patient ID", "Murmur", "split", "cv_fold"]].merge(feats, on="Patient ID")
X_cols = [c for c in feats.columns if c != "Patient ID"]
labelled = df["Murmur"].isin(["Present", "Absent"]).values
y = (df["Murmur"] == "Present").astype(int).values


def make_rf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                                random_state=C.SEED, n_jobs=-1))


df["rf_oof"] = np.nan
for k in range(C.N_CV_FOLDS):
    tr = (df.split == "train") & (df.cv_fold != k) & labelled
    va = (df.split == "train") & (df.cv_fold == k)
    rf = make_rf().fit(df.loc[tr, X_cols], y[tr])
    df.loc[va, "rf_oof"] = rf.predict_proba(df.loc[va, X_cols])[:, 1]

oof = df[df.split == "train"]
keep = oof["Murmur"].isin(["Present", "Absent"])
print(f"random forest, out-of-fold child AUROC: "
      f"{metrics.auroc(oof.loc[keep, 'rf_oof'].values, (oof.loc[keep, 'Murmur'] == 'Present').astype(int).values):.3f}")
oof[["Patient ID", "Murmur", "cv_fold", "rf_oof"]].to_csv(ROOT / "results" / "oof_rf_children.csv", index=False)

final = make_rf().fit(df.loc[(df.split == "train") & labelled, X_cols], y[(df.split == "train") & labelled])
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": final, "columns": X_cols}, ROOT / "models" / "rf_final.joblib", compress=3)
print("saved models/rf_final.joblib")
