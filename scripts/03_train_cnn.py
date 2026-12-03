"""Step 3: train the CNN with 5-fold cross-validation inside the training children (out-of-fold
predictions are what I use to pick thresholds), then train one final model on all training children.
The test children are not touched here.

    python scripts/03_train_cnn.py            # full run (about 40 min on 2 CPU cores, ~10 min on a Colab GPU)
    python scripts/03_train_cnn.py --epochs 5 # quick smoke test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, metrics  # noqa: E402
from hridoy.model import SpecBank, pick_device, recording_scores, train_cnn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=C.EPOCHS)
ap.add_argument("--folds", type=str, default="all", help="e.g. '0' for one fold only")
ap.add_argument("--device", type=str, default="auto", help="auto, cpu or cuda")
args = ap.parse_args()
device = pick_device(args.device)
print("device:", device)

rec = pd.read_csv(ROOT / "cache" / "recordings.csv")
meta = pd.read_csv(ROOT / "cache" / "meta.csv")
bank = SpecBank(np.load(ROOT / "cache" / "specs.npy", mmap_mode="r"), rec)
trainable = rec["site_murmur"].isin(["Present", "Absent"]).values
label = (rec["site_murmur"] == "Present").astype(int).values

folds = range(C.N_CV_FOLDS) if args.folds == "all" else [int(f) for f in args.folds.split(",")]
rec["cnn_oof"] = np.nan
t0 = time.time()
for k in folds:
    tr = np.where((rec.split == "train") & (rec.cv_fold != k) & trainable)[0]
    va = np.where((rec.split == "train") & (rec.cv_fold == k))[0]
    print(f"fold {k}: training on {len(tr)} recordings ({label[tr].sum()} with murmur), scoring {len(va)}")
    model = train_cnn(bank, tr, label[tr], seed=C.SEED + k, epochs=args.epochs, device=device)
    rec.loc[va, "cnn_oof"] = recording_scores(model, bank, va)
    # quick look: child-level AUROC on this fold (Present vs Absent children)
    kids = rec.loc[va].groupby("patient_id")["cnn_oof"].max()
    lab = meta.set_index("Patient ID").loc[kids.index, "Murmur"]
    keep = lab.isin(["Present", "Absent"])
    print(f"  fold {k} child AUROC {metrics.auroc(kids[keep].values, (lab[keep] == 'Present').astype(int).values):.3f}"
          f"  ({(time.time() - t0) / 60:.1f} min so far)")

out = ROOT / "results"
rec[["file", "patient_id", "location", "site_murmur", "quality", "cv_fold", "cnn_oof"]].dropna(subset=["cnn_oof"]) \
    .to_csv(out / "oof_cnn_recordings.csv", index=False)

if args.folds == "all":
    tr = np.where((rec.split == "train") & trainable)[0]
    print(f"final model: training on all {len(tr)} training recordings")
    model = train_cnn(bank, tr, label[tr], seed=C.SEED, epochs=args.epochs, device=device)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models" / "cnn_final.pt")
    with open(ROOT / "models" / "cnn_final.json", "w") as fh:
        json.dump({"channels": C.CNN_CHANNELS, "epochs": args.epochs, "seed": C.SEED, "device": device,
                   "train_recordings": int(len(tr)), "minutes": round((time.time() - t0) / 60, 1)}, fh, indent=2)
    print("saved models/cnn_final.pt")
print(f"done in {(time.time() - t0) / 60:.1f} min")
