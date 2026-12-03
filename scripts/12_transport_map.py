"""Step 12: one picture of where Hridoy works and where it fails. Collects every evaluation (locked test,
three external datasets, by subset) into results/transport_map.json and a forest plot of AUROC.

    python scripts/12_transport_map.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "results", ROOT / "results" / "figures"
J = lambda n: json.load(open(OUT / n))
t, e, c, p = J("test_metrics.json"), J("external_bmdhs.json"), J("external_cinc2016.json"), J("external_pascal.json")
tc = t["held_out_test"]["cnn"]


def row(name, group, task, device, r, n_label, frozen_sens=None, frozen_spec=None):
    return {"name": name, "group": group, "task": task, "device": device, "auroc": r["auroc"], "ci": list(r["auroc_ci"]),
            "n": n_label, "sensitivity": r.get("sensitivity", frozen_sens), "specificity": r.get("specificity", frozen_spec)}


rows = [
    row("CirCor locked test (Brazil, children)", "internal", "murmur", "CirCor electronic stethoscope", tc, f"{tc['tp'] + tc['fn'] + tc['tn'] + tc['fp']} children"),
    row("PASCAL B (Recife, children, 2011)", "same device family", "murmur", "DigiScope digital stethoscope", p["set B, digital stethoscope"], f"{p['set B, digital stethoscope']['n']} recordings"),
    row("BMD-HS (Dhaka, mostly adults)", "new device and population", "valve disease (echo)", "different digital stethoscope", e["main"], f"{e['patients_labelled']} patients"),
    row("PhysioNet 2016, all six databases", "mixed devices", "abnormal heart (any)", "various", c["overall"], f"{c['overall']['n']} recordings"),
]
for db, r in c["by_database"].items():
    rows.append(row(f"PhysioNet 2016 database {db}", "mixed devices", "abnormal heart (any)", "various", r, f"{r['n']} recordings"))
rows.append(row("PASCAL A (public, iPhone app)", "phone app", "murmur", "iStethoscope Pro iPhone app", p["set A, iPhone app"], f"{p['set A, iPhone app']['n']} recordings"))
with open(OUT / "transport_map.json", "w") as fh:
    json.dump(rows, fh, indent=1, default=float)

BLUE, ORANGE, GRAY, INK, INK2, RED = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#c8102e"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": GRAY, "xtick.color": INK2, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(rows) + 1.2))
ys = list(range(len(rows)))[::-1]
for y, r in zip(ys, rows):
    col = BLUE if r["task"] == "murmur" else (ORANGE if "valve" in r["task"] else GRAY)
    small = r["name"].startswith("PhysioNet 2016 database")
    ax.plot(r["ci"], [y, y], color=col, lw=2 if not small else 1.2)
    ax.plot(r["auroc"], y, "o", color=col, ms=8 if not small else 5, mec="white", mew=1.5)
    ax.text(1.02, y, f"{r['auroc']:.2f}  ({r['n']})", va="center", fontsize=9, color=INK2)
ax.axvline(0.5, color=GRAY, ls="--", lw=1)
ax.set_yticks(ys, [("    " if r["name"].startswith("PhysioNet 2016 database") else "") + r["name"] for r in rows])
ax.set_xlim(0.3, 1.0)
ax.set_xlabel("AUROC with 95% CI (0.5 = coin toss). Blue: murmur label. Orange: echo valve disease. Grey: any abnormal heart")
ax.grid(axis="x", color="#e6e6e6")
ax.set_title("Where Hridoy works and where it fails: same frozen model everywhere", loc="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(FIG / "transport_map.png", dpi=200); plt.close(fig)
for r in rows:
    print(f"{r['name']:42s} AUROC {r['auroc']:.3f} ({r['ci'][0]:.2f}-{r['ci'][1]:.2f})  {r['n']}")
