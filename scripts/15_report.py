"""Step 11: one evaluation and error-audit report from whatever the last run produced.
Writes results/EVALUATION_REPORT.md and results/error_audit.csv, and copies both into docs/ for the demo.

    python scripts/15_report.py
"""
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
tm = json.load(open(R / "test_metrics.json"))
ext = json.load(open(R / "external_bmdhs.json")) if (R / "external_bmdhs.json").exists() else None
st = json.load(open(R / "stress_test.json")) if (R / "stress_test.json").exists() else None
sf = json.load(open(R / "v2_safety.json")) if (R / "v2_safety.json").exists() else None
par = json.load(open(R / "parity_check.json"))
onnx = json.load(open(R / "onnx_check.json")) if (R / "onnx_check.json").exists() else None
summ = json.load(open(R / "data_summary.json"))
pct = lambda v: f"{100 * v:.1f}%"
t, rf = tm["held_out_test"]["cnn"], tm["held_out_test"]["rf"]
L = ["# Hridoy evaluation report", "",
     f"Generated from the files in `results/`. Locked test set: {tm['test_children']} children "
     f"(fingerprint `{summ['test_fingerprint']}`). Seed 42.", "",
     "## Version 1 (primary result, test set opened once)", "",
     "| Metric | Hridoy | Random forest |", "|---|---:|---:|",
     f"| AUROC (95% CI) | {t['auroc']:.3f} ({t['auroc_ci'][0]:.3f} to {t['auroc_ci'][1]:.3f}) | {rf['auroc']:.3f} ({rf['auroc_ci'][0]:.3f} to {rf['auroc_ci'][1]:.3f}) |",
     f"| Sensitivity | {pct(t['sensitivity'])} ({t['tp']}/{t['tp'] + t['fn']}) | {pct(rf['sensitivity'])} |",
     f"| Specificity | {pct(t['specificity'])} ({t['tn']}/{t['tn'] + t['fp']}) | {pct(rf['specificity'])} |", ""]
L += ["| Strategy | Referred per 100 | Murmurs missed per 100 | PhysioNet cost per child |", "|---|---:|---:|---:|"]
for k, v in tm["screening_per_100_children"].items():
    L.append(f"| {k} | {v['referred_per_100']:.1f} | {v['murmurs_missed_per_100']:.1f} | {v['physionet_cost_per_child']:,.0f} |")
if sf:
    L += ["", "## Version 2: safety layer (secondary; thresholds from training data, test set already seen)", "",
          f"Rule chosen on cross-validation: {sf['rule_chosen_on_cv']}. Gate thresholds: " +
          ", ".join(f"{k} {v:.4g}" for k, v in sf["gate_thresholds"].items()) + ".", "",
          "| Set | Rule | Murmurs cleared | Murmurs sent to re-record | No-murmur referred | Re-record rate | Cost per child |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for split in ["cv", "test"]:
        for rule_name in ["v1", "v2"] if split == "test" else ["v1", "v2", "v2b"]:
            v = sf[split][rule_name]
            shown = {"v1": "v1", "v2": "v2 (not chosen)", "v2b": "v2b (chosen)"}[rule_name] if split == "cv" else \
                {"v1": "v1", "v2": "v2b (chosen)"}[rule_name]   # the test entry named "v2" holds the chosen v2b rule
            L.append(f"| {split} | {shown} | {v['murmurs_cleared']} | {v['murmurs_rerecord']} | {v['no_murmur_referred']} | "
                     f"{pct(v['rerecord_rate'])} | {v['physionet_cost_per_child']:,.0f} |")
    o = sf["ood"]
    L += ["", f"Out-of-distribution flag (Mahalanobis, 99th percentile of training): clean test {pct(o['clean test recordings'])}, "
          f"white noise 0 dB {pct(o['white noise, SNR 0 dB'])}, 50 Hz hum 0 dB {pct(o['50 Hz hum, SNR 0 dB'])}"
          + (f", Dhaka {pct(o['dhaka']['ood_rate_recordings'])}" if o.get("dhaka") else "") + " of recordings.", "",
          f"Heart-cycle segmentation on {sf['segmentation']['test_recordings']} annotated test recordings: frame accuracy "
          f"{pct(sf['segmentation']['frame_accuracy'])}, heart-rate error {sf['segmentation']['heart_rate_mae_bpm']:.1f} bpm (mean absolute).", "",
          f"Class activation maps: per-frame activation in systole vs diastole, murmur recordings "
          f"{sf['cam_systole_diastole_ratio']['Present']['geometric_mean']:.2f} (95% CI {sf['cam_systole_diastole_ratio']['Present']['ci'][0]:.2f} "
          f"to {sf['cam_systole_diastole_ratio']['Present']['ci'][1]:.2f}), murmur-free {sf['cam_systole_diastole_ratio']['Absent']['geometric_mean']:.2f}.", "",
          f"Site-tag verification: {pct(sf['site_verification']['cv_accuracy'])} accuracy on cross-validation (chance 25%); shipped: "
          f"{sf['site_verification']['shipped']}.", "", "### Error audit (version 2, test)", ""]
    aud = pd.DataFrame(sf["audit_test"])
    aud.to_csv(R / "error_audit.csv", index=False)
    L += ["| Factor | Group | Children | Murmur | Missed | Murmur to re-record | No murmur | False referrals | Re-record rate |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aud.itertuples(index=False):
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} | {pct(r[8])} |")
if ext:
    m = ext["main"]
    L += ["", "## External test, Dhaka (BMD-HS, frozen model and line)", "",
          f"AUROC {m['auroc']:.3f} ({m['auroc_ci'][0]:.3f} to {m['auroc_ci'][1]:.3f}); frozen line {m['tp']}/{ext['disease_patients']} disease referred, "
          f"{m['tn']}/{ext['normal_patients']} healthy cleared; line re-set locally (5-fold CV, 80% target) "
          f"{ext['local_calibration_cv']['target_80']['tp']}/{ext['disease_patients']} referred, {ext['local_calibration_cv']['target_80']['tn']}/{ext['normal_patients']} cleared.", ""]
    L += ["| Group | Referred at frozen line |", "|---|---:|"] + [f"| {b['group']} | {b['caught']}/{b['n']} |" for b in ext["by_disease"]]
if st:
    L += ["", "## Stress test (locked test set, frozen rule)", "", "| Condition | AUROC | Sensitivity | Specificity | Re-record |", "|---|---:|---:|---:|---:|"]
    L += [f"| {c['condition']} | {c['auroc']:.3f} | {pct(c['sensitivity'])} | {pct(c['specificity'])} | {pct(c['rerecord_rate'])} |" for c in st["conditions"]]
L += ["", "## Reproducibility", "", f"Browser vs Python: largest score difference {par['max_abs_score_diff']:.1e} over {par['recordings']} recordings."]
if "safety_layer" in par:
    L.append(f"Safety layer in the browser vs Python: segmentation frames agreeing {pct(par['safety_layer']['segmentation_frames_agreeing'])}, "
             f"OOD distance relative difference {par['safety_layer']['max_rel_diff_ood_distance']:.1e}.")
if onnx:
    L.append(f"ONNX export vs PyTorch: largest difference {onnx['max_abs_diff_vs_pytorch']:.1e} over {onnx['windows_checked']} windows; "
             f"{onnx['ms_per_window_onnxruntime_cpu']:.1f} ms per 4 s window on CPU.")
(R / "EVALUATION_REPORT.md").write_text("\n".join(L) + "\n")
for f in ["EVALUATION_REPORT.md", "error_audit.csv"]:
    if (R / f).exists():
        shutil.copy(R / f, ROOT / "docs" / f)
print("\n".join(L[:30]))
