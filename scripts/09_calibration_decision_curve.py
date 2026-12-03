"""Step 9: are the scores honest probabilities, and is using Hridoy better than referring everyone
or no one? Calibration (expected calibration error, reliability) and decision-curve analysis on the
LOCKED TEST children.

A child's score is the loudest site, so it is a ranking score, not a probability. I map it to a
probability with Platt scaling fitted ONLY on out-of-fold training predictions, then measure on test.
A monotone map never changes a refer/no-refer decision; it only makes the number readable.

    python scripts/09_calibration_decision_curve.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C  # noqa: E402

OUT, FIG = ROOT / "results", ROOT / "results" / "figures"
oof = pd.read_csv(OUT / "oof_cnn_children.csv")
rf_oof = pd.read_csv(OUT / "oof_rf_children.csv")
test = pd.read_csv(OUT / "test_children.csv")
lab = lambda d: d[d.Murmur.isin(["Present", "Absent"])]
oof, rf_oof, test = lab(oof), lab(rf_oof), lab(test)
y_oof, y_rf_oof, y = [(d.Murmur == "Present").astype(int).values for d in (oof, rf_oof, test)]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt(train_scores, train_y):
    m = LogisticRegression(C=1e6).fit(logit(train_scores)[:, None], train_y)
    return lambda s: m.predict_proba(logit(s)[:, None])[:, 1], {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0])}


def ece(p, yy, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out, rows = 0.0, []
    for b in range(bins):
        m = idx == b
        if m.sum():
            out += m.mean() * abs(p[m].mean() - yy[m].mean())
            rows.append({"bin": b, "n": int(m.sum()), "mean_pred": float(p[m].mean()), "observed": float(yy[m].mean())})
    return float(out), rows


cal_cnn, cnn_par = platt(oof.score.values, y_oof)
cal_rf, rf_par = platt(rf_oof.rf_oof.values, y_rf_oof)
p_raw, p_cnn, p_rf = test.score.values, cal_cnn(test.score.values), cal_rf(test.rf.values)
ece_raw, _ = ece(p_raw, y)
ece_cal, rel_rows = ece(p_cnn, y)
ece_rf, _ = ece(p_rf, y)
brier = lambda p: float(np.mean((p - y) ** 2))


def net_benefit(p, pt):
    pred = p >= pt
    n = len(y)
    return float(((pred & (y == 1)).sum() - (pred & (y == 0)).sum() * pt / (1 - pt)) / n)


prev = y.mean()
pts = np.round(np.arange(0.02, 0.61, 0.02), 2)
dca = [{"pt": float(pt), "hridoy": net_benefit(p_cnn, pt), "random_forest": net_benefit(p_rf, pt),
        "refer_everyone": float(prev - (1 - prev) * pt / (1 - pt)), "refer_no_one": 0.0} for pt in pts]
better = [d["pt"] for d in dca if d["hridoy"] > max(d["refer_everyone"], d["random_forest"], 0)]
res = {"test_children_labelled": int(len(y)), "prevalence": float(prev),
       "platt_fitted_on": "out-of-fold training children only", "platt_cnn": cnn_par, "platt_rf": rf_par,
       "ece_raw_score": ece_raw, "ece_calibrated": ece_cal, "ece_rf_calibrated": ece_rf,
       "brier_calibrated": brier(p_cnn), "brier_rf_calibrated": brier(p_rf), "brier_prevalence_only": float(prev * (1 - prev)),
       "reliability_bins": rel_rows, "decision_curve": dca,
       "hridoy_best_range": [min(better), max(better)] if better else None,
       "refer_line_as_probability": float(cal_cnn(np.array([json.load(open(OUT / "decision_rule.json"))["tau_cnn"]]))[0])}
with open(OUT / "calibration_decision_curve.json", "w") as fh:
    json.dump(res, fh, indent=1)

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]
ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
r = pd.DataFrame(rel_rows)
ax.plot(r.mean_pred, r.observed, "-o", color=BLUE, lw=2, ms=6, mec="white")
for _, row in r.iterrows():
    ax.annotate(str(row.n), (row.mean_pred, row.observed), textcoords="offset points", xytext=(5, -12), fontsize=8, color=INK2)
ax.set_xlabel("Predicted probability of a murmur"); ax.set_ylabel("Observed share with a murmur")
ax.set_title(f"Calibration on test (ECE {ece_cal:.3f})", loc="left", fontsize=11)
ax = axes[1]
d = pd.DataFrame(dca)
ax.plot(d.pt, d.hridoy, color=BLUE, lw=2.4, label="Hridoy")
ax.plot(d.pt, d.random_forest, color=ORANGE, lw=2, label="Random forest")
ax.plot(d.pt, d.refer_everyone, color=INK2, lw=1.5, ls="--", label="Refer everyone")
ax.axhline(0, color=GRAY, lw=1, label="Refer no one")
ax.set_ylim(-0.05, prev + 0.03)
ax.set_xlabel("Risk at which a clinician would want a referral (threshold probability)")
ax.set_ylabel("Net benefit")
ax.set_title("Decision curve on the locked test set", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "calibration_decision_curve.png", dpi=200); plt.close(fig)
print(json.dumps({k: v for k, v in res.items() if k not in ("decision_curve", "reliability_bins")}, indent=1))
