"""Step 7: external validation in Bangladesh. The frozen model and the frozen decision rule (no retraining,
no new threshold) on the BUET Multi-disease Heart Sound dataset (BMD-HS): 108 patients recorded at the
National Institute of Cardiovascular Diseases, Dhaka, 8 positions each, 4 kHz, with valve disease
(AS, AR, MR, MS) or normal hearts.

This is a hard, honest test: different country, different device, adults instead of children, a disease
label instead of a murmur label, and diastolic murmurs (AR, MS) that CirCor almost never contains.

The dataset is CC BY-NC-ND 4.0, so I do not copy any of its audio or labels into this repository.
The script downloads it from the authors' GitHub and joins the labels at run time.

    python scripts/07_external_bmdhs.py      # data in $HRIDOY_BMDHS_DIR (default /content/BMD-HS-Dataset)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp, metrics as M  # noqa: E402
from hridoy.model import MurmurCNN  # noqa: E402

BMD_DIR = Path(os.environ.get("HRIDOY_BMDHS_DIR", "/content/BMD-HS-Dataset"))
BMD_REPO = "https://github.com/sani002/BMD-HS-Dataset"
BMD_COMMIT = "4745751855d15ff5fc9aaed29c32ad3ec7a5d409"   # the version I evaluated
OUT, FIG = ROOT / "results", ROOT / "results" / "figures"

if not (BMD_DIR / "train.csv").exists():
    subprocess.run(["git", "clone", BMD_REPO, str(BMD_DIR)], check=True)
    subprocess.run(["git", "-C", str(BMD_DIR), "checkout", "-q", BMD_COMMIT], check=True)

rule = json.load(open(OUT / "decision_rule.json"))
tau, q_gate = rule["tau_cnn"], rule["q_gate"]
model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
model.eval()

lab = pd.read_csv(BMD_DIR / "train.csv")
meta = pd.read_csv(BMD_DIR / "additional_metadata.csv")
SITE = {"Mit": "MV", "Tri": "TV", "Pul": "PV", "Aor": "AV"}

rows = []
with torch.no_grad():
    for _, p in lab.iterrows():
        for k in range(1, 9):
            name = p[f"recording_{k}"]
            x = dsp.load_wav(BMD_DIR / "train" / f"{name}.wav")
            w = torch.from_numpy(dsp.windows(dsp.log_spectrogram(x))[:, None])
            rows.append({"patient_id": p["patient_id"], "recording": name, "posture": name.split("_")[2],
                         "site": SITE[name.split("_")[3]], "score": float(torch.sigmoid(model(w)).mean()),
                         "quality": dsp.quality_index(x)})
rec = pd.DataFrame(rows)
# my scores only: file names are dropped because BMD-HS names encode the diagnosis
rec.drop(columns="recording").round(4).to_csv(OUT / "external_bmdhs_recordings.csv", index=False)


def patient_table(r):
    g = r.groupby("patient_id")
    return pd.DataFrame({"score": g.score.max(), "quality": g.quality.max()})


pt = patient_table(rec).join(lab.set_index("patient_id")[["AS", "AR", "MR", "MS", "N"]]).join(
    meta.set_index("patient_id")[["Age"]])
labelled = pt["N"].notna()                         # patient_022 (mitral valve prolapse) has no label
pt["disease"] = (pt[["AS", "AR", "MR", "MS"]].sum(axis=1) > 0).astype(int)
pt["decision"] = np.where(pt.score >= tau, "Refer", np.where(pt.quality < q_gate, "Re-record", "No murmur found"))
d = pt[labelled]
y, s = d["disease"].values, d["score"].values
pred = (s >= tau).astype(int)
main = M.sens_spec(pred, y)
main.update({"auroc": M.auroc(s, y),
             "auroc_ci": M.bootstrap(lambda i: M.auroc(s[i], y[i]) if len(set(y[i])) == 2 else None, len(y)),
             "sensitivity_ci": M.wilson(main["tp"], main["tp"] + main["fn"]),
             "specificity_ci": M.wilson(main["tn"], main["tn"] + main["fp"])})

# referral counting the re-record path as a referral too (what a health worker would do)
ref3 = (d["decision"] != "No murmur found").astype(int).values
main_with_rerecord = M.sens_spec(ref3, y)


def group_sens(mask, name):
    g = d[mask]
    k = int((g.score >= tau).sum())
    lo, hi = M.wilson(k, len(g))
    return {"group": name, "n": int(len(g)), "caught": k, "sensitivity": k / max(len(g), 1), "ci": [lo, hi]}


sysd = (d.AS == 1) | (d.MR == 1)                  # AS and MR make systolic murmurs
diad_only = ((d.AR == 1) | (d.MS == 1)) & ~sysd   # AR and MS make diastolic murmurs
single = d[["AS", "AR", "MR", "MS"]].sum(axis=1) == 1
by_disease = [group_sens(sysd, "Has a systolic-murmur disease (AS or MR)"),
              group_sens(diad_only, "Diastolic-murmur disease only (AR or MS)")]
for k, nm in [("AS", "Aortic stenosis only"), ("MR", "Mitral regurgitation only"),
              ("AR", "Aortic regurgitation only"), ("MS", "Mitral stenosis only")]:
    by_disease.append(group_sens(single & (d[k] == 1), nm))
by_disease.append(group_sens(d[["AS", "AR", "MR", "MS"]].sum(axis=1) > 1, "More than one valve disease"))

by_age = []
for band, g in d[d.disease == 1].groupby("Age"):
    k = int((g.score >= tau).sum())
    by_age.append({"age": band, "n": int(len(g)), "caught": k})

by_view = {}
for posture in ["sup", "sit"]:
    t = patient_table(rec[rec.posture == posture]).loc[d.index]
    by_view[{"sup": "lying (4 sites)", "sit": "sitting (4 sites)"}[posture]] = {
        "auroc": M.auroc(t.score.values, y), **M.sens_spec((t.score.values >= tau).astype(int), y)}
for site in ["AV", "PV", "TV", "MV"]:
    t = patient_table(rec[rec.site == site]).loc[d.index]
    by_view[f"{site} only (2 recordings)"] = {"auroc": M.auroc(t.score.values, y),
                                             **M.sens_spec((t.score.values >= tau).astype(int), y)}

# ---------- what a local calibration study would buy (threshold only, model frozen) ----------
# A new clinic could record patients who also get an echo and re-set only the refer line.
# I simulate that with 5-fold cross-validation inside BMD-HS, so each patient's threshold comes from other patients.
from sklearn.model_selection import StratifiedKFold  # noqa: E402
local = {}
for target in [0.80, 0.90]:
    pred_local = np.zeros(len(y), dtype=int)
    thr = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(s, y):
        t = M.threshold_for_sensitivity(s[tr], y[tr], target)
        thr.append(t)
        pred_local[te] = (s[te] >= t).astype(int)
    r = M.sens_spec(pred_local, y)
    r["sensitivity_ci"] = M.wilson(r["tp"], r["tp"] + r["fn"])
    r["specificity_ci"] = M.wilson(r["tn"], r["tn"] + r["fp"])
    r["thresholds"] = [round(t, 3) for t in thr]
    sys_mask = (sysd.values)
    r["systolic_disease_caught"] = f"{int(pred_local[sys_mask].sum())}/{int(sys_mask.sum())}"
    r["diastolic_only_caught"] = f"{int(pred_local[diad_only.values].sum())}/{int(diad_only.sum())}"
    local[f"target_{int(target * 100)}"] = r

circor_q = pd.read_csv(ROOT / "cache" / "recordings.csv")["quality"] if (ROOT / "cache" / "recordings.csv").exists() else None
result = {
    "dataset": "BMD-HS (BUET Multi-disease Heart Sound), NICVD Dhaka, commit " + BMD_COMMIT[:7],
    "patients_labelled": int(len(d)), "disease_patients": int(y.sum()), "normal_patients": int((y == 0).sum()),
    "recordings": int(len(rec)), "frozen_rule": {"tau": tau, "q_gate": q_gate},
    "main": main, "with_rerecord_as_referral": main_with_rerecord,
    "decisions": d["decision"].value_counts().to_dict(),
    "by_disease": by_disease, "by_age_disease_patients": by_age, "by_view": by_view,
    "local_calibration_cv": local,
    "mvp_patient": {"score": float(pt.loc["patient_022", "score"]), "decision": pt.loc["patient_022", "decision"]},
    "quality_median": {"bmdhs": float(rec.quality.median()),
                       "circor": float(circor_q.median()) if circor_q is not None else None},
    "label_note": "Disease label from the dataset (valve disease vs normal), not a murmur label.",
}
with open(OUT / "external_bmdhs.json", "w") as fh:
    json.dump(result, fh, indent=2, default=float)

# ---------- figure: who it catches in Dhaka ----------
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(8.4, 4.0))
bd = [b for b in by_disease if b["n"] > 0]
ys = np.arange(len(bd))[::-1]
DIASTOLIC = {"Diastolic-murmur disease only (AR or MS)", "Aortic regurgitation only", "Mitral stenosis only"}
for yy, b in zip(ys, bd):
    col = ORANGE if b["group"] in DIASTOLIC else (GRAY if b["group"].startswith("More than") else BLUE)
    ax.barh(yy, b["sensitivity"], color=col, height=0.6)
    ax.plot(b["ci"], [yy, yy], color=INK2, lw=1)
    ax.text(1.03, yy, f"{b['caught']}/{b['n']}", va="center", color=INK, fontsize=10)
ax.set_yticks(ys, [b["group"] for b in bd])
ax.set_xlim(0, 1.15); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.set_title("Dhaka: valve-disease patients referred at the frozen line (blue systolic, orange diastolic)", loc="right", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "external_bmdhs_by_disease.png", dpi=200); plt.close(fig)

print(json.dumps({k: result[k] for k in ["patients_labelled", "main", "with_rerecord_as_referral", "decisions",
                                          "by_disease", "local_calibration_cv", "mvp_patient",
                                          "quality_median"]}, indent=1, default=float))
