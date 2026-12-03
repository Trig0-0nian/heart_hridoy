"""Step 1: load CirCor, use (or make) the locked child-level split, and cache spectrograms,
quality scores and baseline features for every recording.

    python scripts/01_prepare.py            # uses splits/patient_split.csv (committed)
    python scripts/01_prepare.py --resplit  # rebuilds the split from the seed
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, data, dsp, features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--resplit", action="store_true")
args = ap.parse_args()

meta = data.load_meta()
rec = data.load_recordings(meta)
print(f"children {len(meta)} | recordings {len(rec)}")
assert len(meta) == C.EXPECTED_PATIENTS and len(rec) == C.EXPECTED_RECORDINGS, "not CirCor v1.0.3"

split_csv = ROOT / "splits" / "patient_split.csv"
if args.resplit or not split_csv.exists():
    meta = data.make_split(meta)
    cols = ["Patient ID", "group", "split", "cv_fold", "Murmur", "Outcome", "Age", "Sex", "Campaign",
            "Murmur locations", "Most audible location", "Systolic murmur grading", "Diastolic murmur grading"]
    meta[cols].sort_values("Patient ID").to_csv(split_csv, index=False)
    print("wrote", split_csv)
else:
    meta = data.attach_split(meta, split_csv)
    print("using committed split", split_csv)

test_ids = sorted(meta.loc[meta.split == "test", "Patient ID"].astype(int))
fingerprint = hashlib.sha256(",".join(map(str, test_ids)).encode()).hexdigest()[:16]
print("test fingerprint", fingerprint)

cache = ROOT / "cache"
cache.mkdir(exist_ok=True)
specs, offsets, quality, duration, feat_rows = [], [0], [], [], []
for i, r in rec.iterrows():
    x = dsp.load_wav(os.path.join(C.DATA_DIR, r["file"]))
    s = dsp.log_spectrogram(x)
    specs.append(s.astype(np.float16))
    offsets.append(offsets[-1] + s.shape[1])
    quality.append(dsp.quality_index(x))
    duration.append(len(x) / C.SR)
    feat_rows.append({"patient_id": r["patient_id"], "location": r["location"], **features.recording_features(x)})
    if i % 500 == 0:
        print(f"  {i}/{len(rec)}")

rec["quality"] = np.round(quality, 4)
rec["duration_s"] = np.round(duration, 3)
rec["spec_start"], rec["spec_end"] = offsets[:-1], offsets[1:]
rec = rec.merge(meta[["Patient ID", "split", "cv_fold"]], left_on="patient_id", right_on="Patient ID").drop(columns="Patient ID")
np.save(cache / "specs.npy", np.concatenate(specs, axis=1))
rec.to_csv(cache / "recordings.csv", index=False)
features.patient_table(meta, pd.DataFrame(feat_rows)).to_csv(cache / "patient_features.csv", index=False)
meta.to_csv(cache / "meta.csv", index=False)

summary = {"children": len(meta), "independent_children": int(meta.group.nunique()), "recordings": len(rec),
           "hours": round(rec.duration_s.sum() / 3600, 2), "train_children": int((meta.split == "train").sum()),
           "test_children": int((meta.split == "test").sum()), "test_fingerprint": fingerprint,
           "murmur_by_split": pd.crosstab(meta.Murmur, meta.split).to_dict(),
           "outcome_by_split": pd.crosstab(meta.Outcome, meta.split).to_dict(),
           "duration_s": rec.duration_s.describe().round(2).to_dict(),
           "quality": rec.quality.describe().round(3).to_dict()}
(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results" / "data_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps(summary, indent=2))
