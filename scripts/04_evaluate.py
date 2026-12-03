"""Step 4: choose the decision rule on cross-validation, then open the locked test set ONCE.

Decision rule (fixed before looking at test):
  * Refer            if the child's murmur score >= tau  (tau = 90% sensitivity on out-of-fold predictions)
  * Re-record        if score < tau but even the child's best recording is noisy (quality < q_gate)
  * No murmur found  otherwise
Bad audio can only turn an all-clear into a re-record. It can never hide a referral.

    python scripts/04_evaluate.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, metrics as M  # noqa: E402
from hridoy.model import MurmurCNN, SpecBank, recording_scores  # noqa: E402

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True})

meta = pd.read_csv(ROOT / "cache" / "meta.csv").set_index("Patient ID")
rec = pd.read_csv(ROOT / "cache" / "recordings.csv")


def children(rec_scores, col):
    g = rec_scores.groupby("patient_id")
    t = pd.DataFrame({"score": g[col].max(), "quality": g["quality"].max(), "n_recordings": g.size()})
    t.index.name = "Patient ID"
    cols = ["Murmur", "Outcome", "Age", "Campaign", "Systolic murmur grading", "Diastolic murmur grading",
            "Most audible location"]
    return t.join(meta[cols])


# ---------------------------------------------------------------- 1. rule from cross-validation only
oof = children(pd.read_csv(OUT / "oof_cnn_recordings.csv"), "cnn_oof")
rf_oof = pd.read_csv(OUT / "oof_rf_children.csv").set_index("Patient ID")
lab_oof = oof["Murmur"].isin(["Present", "Absent"])
y_oof = (oof.loc[lab_oof, "Murmur"] == "Present").astype(int).values
tau = M.threshold_for_sensitivity(oof.loc[lab_oof, "score"].values, y_oof)
rf_lab = rf_oof["Murmur"].isin(["Present", "Absent"])
tau_rf = M.threshold_for_sensitivity(rf_oof.loc[rf_lab, "rf_oof"].values,
                                     (rf_oof.loc[rf_lab, "Murmur"] == "Present").astype(int).values)
q_gate = float(np.percentile(oof["quality"], 10))   # bottom 10% of training children by best recording
q_tertiles = [float(v) for v in np.percentile(oof["quality"], [100 / 3, 200 / 3])]
rule = {"tau_cnn": tau, "tau_rf": tau_rf, "q_gate": q_gate, "quality_tertiles_train": q_tertiles,
        "target_sensitivity": C.TARGET_SENSITIVITY, "chosen_on": "out-of-fold predictions, training children only"}
with open(OUT / "decision_rule.json", "w") as fh:
    json.dump(rule, fh, indent=2)
print("decision rule:", rule)


def decide(score, quality):
    return np.where(score >= tau, "Refer", np.where(quality < q_gate, "Re-record", "No murmur found"))


def binary_block(scores, y, thr, n_boot_seed=C.SEED):
    pred = (scores >= thr).astype(int)
    r = M.sens_spec(pred, y)
    r["auroc"] = M.auroc(scores, y)
    r["auroc_ci"] = M.bootstrap(lambda i: M.auroc(scores[i], y[i]) if len(set(y[i])) == 2 else None, len(y))
    r["sensitivity_ci"] = M.wilson(r["tp"], r["tp"] + r["fn"])
    r["specificity_ci"] = M.wilson(r["tn"], r["tn"] + r["fp"])
    r["threshold"] = thr
    return r


cv = {"cnn": binary_block(oof.loc[lab_oof, "score"].values, y_oof, tau),
      "rf": binary_block(rf_oof.loc[rf_lab, "rf_oof"].values,
                         (rf_oof.loc[rf_lab, "Murmur"] == "Present").astype(int).values, tau_rf)}
oof["decision"] = decide(oof["score"].values, oof["quality"].values)

# ---------------------------------------------------------------- 2. open the locked test set
test_rec = rec[rec.split == "test"].copy()
model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
bank = SpecBank(np.load(ROOT / "cache" / "specs.npy", mmap_mode="r"), rec)
test_rec["cnn"] = recording_scores(model, bank, test_rec.index.values)
test = children(test_rec, "cnn")
rf = joblib.load(ROOT / "models" / "rf_final.joblib")
feats = pd.read_csv(ROOT / "cache" / "patient_features.csv").set_index("Patient ID")
test["rf"] = rf["model"].predict_proba(feats.loc[test.index, rf["columns"]])[:, 1]
test["decision"] = decide(test["score"].values, test["quality"].values)
test_rec.to_csv(OUT / "test_recordings_scored.csv", index=False)

lab = test["Murmur"].isin(["Present", "Absent"])
y = (test.loc[lab, "Murmur"] == "Present").astype(int).values
held = {"cnn": binary_block(test.loc[lab, "score"].values, y, tau),
        "rf": binary_block(test.loc[lab, "rf"].values, y, tau_rf)}

# ---------------------------------------------------------------- 3. what it means per 100 children screened
n = len(test)
present = (test["Murmur"] == "Present").values
abnormal = (test["Outcome"] == "Abnormal").values
strategies = {
    "Refer everyone": np.ones(n, bool),
    "Refer no one": np.zeros(n, bool),
    "Random forest baseline": (test["rf"] >= tau_rf).values,
    "Hridoy (refer or re-record)": (test["decision"] != "No murmur found").values,
}
screen = {}
for name, ref in strategies.items():
    def cost_i(i, ref=ref):
        return M.outcome_cost(ref[i], abnormal[i])
    screen[name] = {"referred_per_100": 100 * ref.mean(),
                    "murmurs_missed_per_100": 100 * (present & ~ref).sum() / n,
                    "murmurs_caught_of_present": f"{(present & ref).sum()}/{present.sum()}",
                    "physionet_cost_per_child": M.outcome_cost(ref, abnormal),
                    "physionet_cost_ci": M.bootstrap(cost_i, n)}
dec = test["decision"].value_counts().to_dict()
pred3 = test["decision"].map({"Refer": "Present", "Re-record": "Unknown", "No murmur found": "Absent"}).values
wa = M.weighted_accuracy(pred3, test["Murmur"].values)
wa_rf = M.weighted_accuracy(np.where(test["rf"] >= tau_rf, "Present", "Absent"), test["Murmur"].values)
unknown_dec = test.loc[test.Murmur == "Unknown", "decision"].value_counts().to_dict()
missed = test[(test.Murmur == "Present") & (test.decision == "No murmur found")]
caught_by_rerecord = int(((test.Murmur == "Present") & (test.decision == "Re-record")).sum())

# ---------------------------------------------------------------- 4. where it fails
def subgroup_rows(df, label, split_name):
    rows = []
    d = df[df.Murmur.isin(["Present", "Absent"])].copy()
    d["pred"] = (d["score"] >= tau).astype(int)
    d["grade"] = np.where(d.Murmur == "Absent", "no murmur", d["Systolic murmur grading"].fillna("diastolic only"))
    d["quality_band"] = pd.cut(d["quality"], [-1, q_tertiles[0], q_tertiles[1], 2], labels=["low", "mid", "high"])
    d["age"] = d["Age"].fillna("Not recorded (mostly pregnant patients)")
    for col, nice in [("grade", "Murmur grade (Levine)"), ("age", "Age group"), ("Campaign", "Campaign"),
                      ("quality_band", "Recording quality"), ("Most audible location", "Loudest site")]:
        for val, g in d.groupby(col, observed=True):
            pos, neg = g[g.Murmur == "Present"], g[g.Murmur == "Absent"]
            row = {"set": split_name, "factor": nice, "group": str(val), "n_murmur": len(pos), "n_no_murmur": len(neg)}
            if len(pos):
                row["sensitivity"] = pos.pred.mean()
                row["sens_ci_low"], row["sens_ci_high"] = M.wilson(int(pos.pred.sum()), len(pos))
            if len(neg) and col != "grade" and col != "Most audible location":
                row["specificity"] = 1 - neg.pred.mean()
                row["spec_ci_low"], row["spec_ci_high"] = M.wilson(int((1 - neg.pred).sum()), len(neg))
            rows.append(row)
    return rows


fail = pd.DataFrame(subgroup_rows(test, "score", "test") + subgroup_rows(oof, "score", "cv")
                    + subgroup_rows(pd.concat([test, oof]), "score", "all_942"))
fail.round(3).to_csv(OUT / "failure_analysis.csv", index=False)

sens, spec = held["cnn"]["sensitivity"], held["cnn"]["specificity"]
ppv_table = {f"{p:.1%}": sens * p / (sens * p + (1 - spec) * (1 - p)) for p in [0.005, 0.02, 0.05, 0.10, present[lab.values].mean()]}

results = {
    "test_children": int(n), "test_murmur_counts": test["Murmur"].value_counts().to_dict(),
    "decision_rule": rule,
    "cross_validation": cv,
    "held_out_test": held,
    "hridoy_decisions_test": dec,
    "unknown_children_decisions": unknown_dec,
    "murmur_children_missed": missed.reset_index()[["Patient ID", "Systolic murmur grading", "Age", "quality", "score"]]
                              .round(3).to_dict(orient="records"),
    "murmur_children_sent_to_rerecord": caught_by_rerecord,
    "screening_per_100_children": screen,
    "weighted_accuracy": {"hridoy": wa, "random_forest": wa_rf,
                          "context": "PhysioNet 2022 winner HearHeart scored 0.780 on the hidden test set; "
                                     "my test set is a different (smaller) held-out part of the public data."},
    "ppv_at_other_prevalences": ppv_table,
    "abnormal_outcome_children": {"n": int(abnormal.sum()),
                                  "referred_by_hridoy": int((abnormal & strategies["Hridoy (refer or re-record)"]).sum()),
                                  "referred_by_rf": int((abnormal & strategies["Random forest baseline"]).sum()),
                                  "with_expert_murmur_present": int((abnormal & present).sum())},
    "rerecord_gate": {
        "test_rerecords": int((test.decision == "Re-record").sum()),
        "test_murmurs_rescued": caught_by_rerecord,
        "cv_rerecords": int((oof.decision == "Re-record").sum()), "cv_children": int(len(oof)),
        "cv_murmurs_below_threshold": int(((oof.Murmur == "Present") & (oof.score < tau)).sum()),
        "cv_murmurs_rescued": int(((oof.Murmur == "Present") & (oof.decision == "Re-record")).sum()),
        "cv_unknown_rerecord_rate": float((oof.loc[oof.Murmur == "Unknown", "decision"] == "Re-record").mean()),
        "cv_absent_rerecord_rate": float((oof.loc[oof.Murmur == "Absent", "decision"] == "Re-record").mean())},
}
with open(OUT / "test_metrics.json", "w") as fh:
    json.dump(results, fh, indent=2, default=float)
test.reset_index().round(4).to_csv(OUT / "test_children.csv", index=False)
oof.reset_index().round(4).to_csv(OUT / "oof_cnn_children.csv", index=False)

# ---------------------------------------------------------------- 5. figures
# ROC on the locked test set
fig, ax = plt.subplots(figsize=(5.2, 5))
for key, col, name in [("score", BLUE, "Hridoy CNN"), ("rf", ORANGE, "Random forest baseline")]:
    fpr, tpr, _ = roc_curve(y, test.loc[lab, key].values)
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{name}  AUROC {held['cnn' if key == 'score' else 'rf']['auroc']:.2f}")
    b = held["cnn" if key == "score" else "rf"]
    ax.plot(1 - b["specificity"], b["sensitivity"], "o", ms=9, color=col, mec="white", mew=2)
ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
ax.set_xlabel("False referrals (1 - specificity)")
ax.set_ylabel("Murmurs caught (sensitivity)")
ax.set_title(f"Locked test set: {lab.sum()} children", loc="left", color=INK)
ax.legend(loc="lower right", frameon=False)
ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
fig.tight_layout(); fig.savefig(FIG / "roc_test.png", dpi=200); plt.close(fig)

# Sensitivity by murmur grade, all 942 children (out-of-fold + test)
g = fail[(fail.set == "all_942") & (fail.factor == "Murmur grade (Levine)")].copy()
order = [x for x in ["I/VI", "II/VI", "III/VI"] if x in set(g.group)]   # the single diastolic-only murmur is in the table
g = g.set_index("group").loc[order]
fig, ax = plt.subplots(figsize=(5.6, 3.6))
xs = np.arange(len(g))
ax.bar(xs, g.sensitivity, width=0.55, color=BLUE)
ax.errorbar(xs, g.sensitivity, yerr=[g.sensitivity - g.sens_ci_low, g.sens_ci_high - g.sensitivity],
            fmt="none", ecolor=INK2, capsize=4, lw=1)
for x, (s, k) in enumerate(zip(g.sensitivity, g.n_murmur)):
    ax.text(x, 0.04, f"{s:.0%}\n(n={k})", ha="center", va="bottom", color="white", fontsize=10, fontweight="bold")
ax.axhline(C.TARGET_SENSITIVITY, color=GRAY, ls="--", lw=1)
ax.text(-0.27, C.TARGET_SENSITIVITY + 0.015, "90% target", ha="left", color=INK2, fontsize=9)
ax.set_xticks(xs, [o if o == "diastolic only" else f"Grade {o}" for o in order])
ax.set_ylim(0, 1.05); ax.set_ylabel("Murmurs caught")
ax.set_title("Soft murmurs are the ones it misses (all 942 children)", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "sensitivity_by_grade.png", dpi=200); plt.close(fig)

# Score distribution on test with the threshold
fig, ax = plt.subplots(figsize=(7.4, 3.6))
bins = np.linspace(0, 1, 26)
for lbl, col in [("Absent", BLUE), ("Present", ORANGE), ("Unknown", AQUA)]:
    ax.hist(test.loc[test.Murmur == lbl, "score"], bins=bins, histtype="step", lw=2, color=col,
            label=f"{lbl} (n={int((test.Murmur == lbl).sum())})")
ax.axvline(tau, color=INK, lw=1.2)
ax.text(tau + 0.01, ax.get_ylim()[1] * 0.92, f"refer above {tau:.2f}", color=INK, fontsize=9)
ax.set_xlabel("Hridoy murmur score (child = loudest site)")
ax.set_ylabel("Children")
ax.legend(frameon=False, title="Expert label", title_fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.set_title("Locked test set", loc="left", color=INK)
fig.tight_layout(); fig.savefig(FIG / "score_distribution_test.png", dpi=200); plt.close(fig)

import platform, scipy, sklearn, matplotlib  # noqa: E402,E401
with open(OUT / "environment.json", "w") as fh:
    json.dump({"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
               "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "torch": torch.__version__,
               "matplotlib": matplotlib.__version__, "platform": platform.platform(),
               "cnn_trained_on": json.load(open(ROOT / "models" / "cnn_final.json")).get("device", "cpu")}, fh, indent=2)
print(json.dumps({k: results[k] for k in ["held_out_test", "hridoy_decisions_test", "unknown_children_decisions",
                                           "screening_per_100_children", "weighted_accuracy",
                                           "ppv_at_other_prevalences"]}, indent=1, default=float))
