"""Step 10: external test on the PhysioNet/CinC Challenge 2016 heart sound database: 3,240 recordings
from six databases collected by groups around the world, children and adults, mostly valve disease or
coronary artery disease, 2 kHz (resampled to 4 kHz). Frozen model and frozen rule.

The label here is Normal/Abnormal for the whole heart, not murmur, and many abnormal recordings are
coronary artery disease, which makes no murmur. So this tests how far a murmur detector reaches into
"abnormal heart" in other hands, devices and countries. It is not the task Hridoy was built for.

Subjects contributed 1 to 6 recordings and subject IDs are not provided, so the intervals below
(recording-level bootstrap) are narrower than a subject-level analysis would give.

    python scripts/10_external_cinc2016.py     # data in $HRIDOY_CINC2016_DIR (default /content/cinc2016)
"""
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import external as X  # noqa: E402

DATA = Path(os.environ.get("HRIDOY_CINC2016_DIR", "/content/cinc2016"))
OUT = ROOT / "results"

if not (DATA / "training" / "training-a" / "REFERENCE.csv").exists():
    DATA.mkdir(parents=True, exist_ok=True)
    z = DATA / "training.zip"
    subprocess.run(["wget", "-q", "-O", str(z), "https://physionet.org/files/challenge-2016/1.0.0/training.zip"], check=True)
    with zipfile.ZipFile(z) as fh:
        fh.extractall(DATA)

# verify every file I use against each database's own SHA256SUMS
checked = bad = 0
for d in sorted((DATA / "training").glob("training-*")):
    for line in open(d / "SHA256SUMS"):
        h, f = line.split(maxsplit=1)
        f = f.strip().lstrip("*")
        if f.endswith(".wav") or f == "REFERENCE.csv":
            checked += 1
            bad += hashlib.sha256((d / f).read_bytes()).hexdigest() != h
assert bad == 0, f"{bad} files fail their checksum"
print(f"verified {checked} files")

model, tau, q_gate = X.frozen()
rows = []
for d in sorted((DATA / "training").glob("training-*")):
    ref = pd.read_csv(d / "REFERENCE.csv", header=None, names=["record", "label"])
    for _, r in ref.iterrows():
        s, q = X.score(model, X.load_any(d / f"{r.record}.wav"))
        rows.append({"database": d.name[-1], "record": r.record, "abnormal": int(r.label == 1), "score": s, "quality": q})
rec = pd.DataFrame(rows)
rec[["database", "record", "score", "quality"]].round(4).to_csv(OUT / "external_cinc2016_recordings.csv", index=False)

res = {"dataset": "PhysioNet/CinC Challenge 2016 training set (Liu et al. 2016), ODC-By 1.0",
       "files_verified": checked, "frozen_rule": {"tau": tau, "q_gate": q_gate},
       "overall": X.report(rec.score, rec.abnormal, rec.quality, tau, q_gate), "by_database": {}}
for db, g in rec.groupby("database"):
    res["by_database"][db] = X.report(g.score, g.abnormal, g.quality, tau, q_gate)
with open(OUT / "external_cinc2016.json", "w") as fh:
    json.dump(res, fh, indent=1, default=float)
o = res["overall"]
print(f"overall n={o['n']} abnormal={o['positives']} AUROC {o['auroc']:.3f} {o['auroc_ci']} sens {o['sensitivity']:.3f} spec {o['specificity']:.3f}")
for db, r in res["by_database"].items():
    print(f"  {db}: n={r['n']:4d} abnormal={r['positives']:3d} AUROC {r['auroc']:.3f}  sens {r['sensitivity']:.3f}  spec {r['specificity']:.3f}  re-record {r['rerecord_rate']:.2f}")
