"""Step 11: external test on the PASCAL Classifying Heart Sounds Challenge data (Bentley et al. 2011),
which has MURMUR labels and two very different recording routes:
  * set A: recorded by the public with the iStethoscope Pro iPhone app (44.1 kHz, resampled to 4 kHz)
  * set B: a clinical trial with the DigiScope digital stethoscope (4 kHz)
Frozen model and frozen rule; murmur vs normal. Set A also has "artifact" recordings (noise, speech,
music), which test whether the re-record rule fires on real bad audio.

I use a public repackaging of the data (Kaggle "Heartbeat Sounds", pinned GitHub mirror below); two
independent copies agreed byte for byte on all 273 files they share. Evaluation only; no audio is copied
into this repository.

    python scripts/11_external_pascal.py     # data in $HRIDOY_PASCAL_DIR (default /content/pascal)
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import external as X  # noqa: E402

DATA = Path(os.environ.get("HRIDOY_PASCAL_DIR", "/content/pascal"))
MIRROR, COMMIT = "https://github.com/Hub-Varith/heartbeat-classification", "6faf9ca13e3232f5e6142bdf858779449b0293ce"
OUT = ROOT / "results"
if not (DATA / "set_a.csv").exists():
    tmp = DATA.parent / "pascal_mirror"
    subprocess.run(["git", "clone", MIRROR, str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "-q", COMMIT], check=True)
    DATA.mkdir(parents=True, exist_ok=True)
    for p in (tmp / "dataset").iterdir():
        os.replace(p, DATA / p.name)

model, tau, q_gate = X.frozen()
rows = []
for s in ["a", "b"]:
    for f in sorted((DATA / f"set_{s}").glob("*.wav")):
        name = f.name.replace("Btraining_", "")
        label = name.split("_")[0] if s == "b" else name.split("__")[0]
        if "unlabelled" in label:
            continue
        noisy = "noisy" in name
        m = re.search(r"_(\d+)_\d+", name)
        sc, q = X.score(model, X.load_any(f))
        rows.append({"set": s, "file": f.name, "label": label, "noisy": noisy,
                     "subject": f"{s}{m.group(1)}" if (s == "b" and m) else f"{s}:{f.name}", "score": sc, "quality": q})
rec = pd.DataFrame(rows)
rec[["set", "file", "score", "quality"]].round(4).to_csv(OUT / "external_pascal_recordings.csv", index=False)

res = {"dataset": "PASCAL Classifying Heart Sounds Challenge (Bentley et al. 2011), Kaggle repackaging, mirror commit " + COMMIT[:7],
       "frozen_rule": {"tau": tau, "q_gate": q_gate}, "label_counts": rec.groupby(["set", "label"]).size().to_dict()}
res["label_counts"] = {f"{k[0]}:{k[1]}": int(v) for k, v in res["label_counts"].items()}
for s, name in [("a", "set A, iPhone app"), ("b", "set B, digital stethoscope")]:
    g = rec[(rec.set == s) & rec.label.isin(["murmur", "normal"])]
    res[name] = X.report(g.score, (g.label == "murmur").astype(int), g.quality, tau, q_gate)
    if s == "b":
        clean = g[~g.noisy]
        res[name + ", clean recordings only"] = X.report(clean.score, (clean.label == "murmur").astype(int), clean.quality, tau, q_gate)
        k = g.groupby("subject").agg(score=("score", "max"), quality=("quality", "max"), label=("label", "first"))
        res[name + ", per subject (loudest recording)"] = X.report(k.score, (k.label == "murmur").astype(int), k.quality, tau, q_gate)
# does the re-record rule fire on real bad audio?
a = rec[rec.set == "a"]
res["set A re-record rate by label"] = {lab: float(((g.score < tau) & (g.quality < q_gate)).mean()) for lab, g in a.groupby("label")}
res["set A refer rate by label"] = {lab: float((g.score >= tau).mean()) for lab, g in a.groupby("label")}
res["set A median quality by label"] = {lab: float(g.quality.median()) for lab, g in a.groupby("label")}
with open(OUT / "external_pascal.json", "w") as fh:
    json.dump(res, fh, indent=1, default=float)
for k, v in res.items():
    if isinstance(v, dict) and "auroc" in v:
        print(f"{k:55s} n={v['n']:3d} murmur={v['positives']:3d} AUROC {v['auroc']:.3f} ({v['auroc_ci'][0]:.2f}-{v['auroc_ci'][1]:.2f}) "
              f"sens {v['sensitivity']:.2f} spec {v['specificity']:.2f} re-rec {v['rerecord_rate']:.2f}")
print("set A re-record by label:", {k: round(v, 2) for k, v in res["set A re-record rate by label"].items()})
print("set A refer by label:", {k: round(v, 2) for k, v in res["set A refer rate by label"].items()})
