"""Step 9: the safety layer (version 2 of the decision rule) and the explainability checks.

  * pre-model signal checks (clipping, SNR, heart-band energy via Butterworth band-pass, steady beat)
  * multi-site rules: which sites count, when one site's Refer wins, when missing or noisy sites force Re-record
  * a "borderline" flag for clean recordings that score just under the line
  * an out-of-distribution flag (Mahalanobis distance of the CNN embedding)
  * heart-cycle segmentation (S1 / systole / S2 / diastole), checked against the CirCor annotations
  * where the CNN listens (class activation maps), checked against systole and diastole
  * can the audio verify the site tag? (a site classifier on the embedding)

HONESTY NOTE. The locked test set was opened once for version 1 (scripts/04). Every threshold here is fit on
training recordings or chosen on cross-validation only, but the test numbers for version 2 are reported as
secondary results because the test set is no longer unseen.

    python scripts/13_safety_layer.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp, gate, metrics as M, segment  # noqa: E402
from hridoy.explain import cam_and_embedding  # noqa: E402
from hridoy.model import MurmurCNN, SpecBank  # noqa: E402

OUT = ROOT / "results"
t0 = time.time()
rule = json.load(open(OUT / "decision_rule.json"))
TAU = rule["tau_cnn"]
model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
model.eval()
rec = pd.read_csv(ROOT / "cache" / "recordings.csv")
meta = pd.read_csv(ROOT / "cache" / "meta.csv").set_index("Patient ID")
bank = SpecBank(np.load(ROOT / "cache" / "specs.npy", mmap_mode="r"), rec)
sums = {}
for line in open(ROOT / "splits" / "SHA256SUMS_circor_v1.0.3.txt"):
    h, rel = line.split(maxsplit=1)
    sums[rel.strip()] = h

# ------------------------------------------------------------------ 1. per-recording measurements
import hashlib  # noqa: E402
rows, embs, cams, specs = [], [], {}, {}
for i, r in rec.iterrows():
    x = dsp.load_wav(os.path.join(C.DATA_DIR, r["file"]))
    spec = bank.get(i)
    cam, emb, _ = cam_and_embedding(model, spec)
    ck = gate.signal_checks(x)
    tsv = os.path.join(C.DATA_DIR, r["file"][:-4] + ".tsv")
    rel = r["file"][:-4] + ".tsv"
    has_tsv = os.path.exists(tsv) and hashlib.sha256(open(tsv, "rb").read()).hexdigest() == sums.get(rel)
    rows.append({**ck, "has_tsv": has_tsv})
    embs.append(emb)
    if has_tsv:
        cams[i] = cam
    if i % 500 == 0:
        print(f"  measured {i}/{len(rec)} ({time.time() - t0:.0f}s)")
rec = pd.concat([rec, pd.DataFrame(rows)], axis=1)
E = np.stack(embs)
train = (rec.split == "train").values

# ------------------------------------------------------------------ 2. thresholds from training recordings only
TH = {"clip_max": float(np.percentile(rec.loc[train, "clip_rate"], 99)),
      "snr_min": float(np.percentile(rec.loc[train, "snr_db"], 1)),
      "band_min": float(np.percentile(rec.loc[train, "band_ratio"], 1)),
      "quality_min": float(np.percentile(rec.loc[train, "quality"], 2))}
status = [gate.site_status(r, r["quality"], TH) for _, r in rec.iterrows()]
rec["usable"] = [s[0] for s in status]
rec["reason"] = [s[1] for s in status]
print("gate thresholds:", {k: round(v, 4) for k, v in TH.items()})
print("unusable recordings by reason (train):", rec[train].reason.value_counts().to_dict())

lw = LedoitWolf().fit(E[train])
dist = np.sqrt(lw.mahalanobis(E))
OOD_TH = float(np.percentile(dist[train], 99))
rec["ood_dist"] = dist
rec["ood"] = dist > OOD_TH

# ------------------------------------------------------------------ 3. the version-2 child rule
def child_decisions(r, score_col, tau=TAU, tau_lo=None, min_sites=2, keep_v1_quality=False):
    out = []
    for pid, g in r.groupby("patient_id"):
        u = g[g.usable]
        refer = u[u[score_col] >= tau]
        if len(refer):
            dec, why = "Refer", f"murmur at {refer.sort_values(score_col).iloc[-1].location}"
        elif len(u) < min_sites:
            dec, why = "Re-record", "fewer than two usable sites"
        elif ((~g.usable) & (g[score_col] >= tau)).any():
            dec, why = "Re-record", "a noisy site scored high"
        elif keep_v1_quality and g.quality.max() < rule["q_gate"]:
            dec, why = "Re-record", "no site has a clear heartbeat"
        else:
            dec, why = "No murmur found", "clean sites below the line"
        best = float(u[score_col].max()) if len(u) else float("nan")
        out.append({"patient_id": pid, "decision": dec, "why": why, "score_usable_max": best,
                    "score_all_max": float(g[score_col].max()), "n_sites": len(g), "n_usable": len(u),
                    "borderline": bool(dec == "No murmur found" and tau_lo is not None and best >= tau_lo),
                    "ood_any": bool(g.ood.any()) if "ood" in g else False})
    return pd.DataFrame(out).set_index("patient_id").join(meta[["Murmur", "Outcome", "Age", "Systolic murmur grading",
                                                                 "Most audible location", "Campaign"]])


def v1_decisions(r, score_col):
    g = r.groupby("patient_id")
    s, q = g[score_col].max(), g.quality.max()
    d = np.where(s >= TAU, "Refer", np.where(q < rule["q_gate"], "Re-record", "No murmur found"))
    return pd.DataFrame({"decision": d}, index=s.index).join(meta[["Murmur", "Outcome"]])


def summarize(kids):
    lab = kids[kids.Murmur.isin(["Present", "Absent"])]
    y = (lab.Murmur == "Present").values
    ref, rr = (lab.decision == "Refer").values, (lab.decision == "Re-record").values
    clear = (lab.decision == "No murmur found").values
    abnormal = (kids.Outcome == "Abnormal").values
    referred_any = (kids.decision != "No murmur found").values
    return {"children": int(len(kids)), "sensitivity_refer": float(ref[y].mean()), "specificity": float(1 - ref[~y].mean()),
            "murmurs_cleared": int((clear & y).sum()), "murmurs_rerecord": int((rr & y).sum()),
            "no_murmur_referred": int((ref & ~y).sum()), "rerecord_rate": float((kids.decision == "Re-record").mean()),
            "referred_or_rerecord_per_100": float(100 * referred_any.mean()),
            "physionet_cost_per_child": M.outcome_cost(referred_any, abnormal),
            "borderline_rate": float(kids.borderline.mean()) if "borderline" in kids else None,
            "murmurs_cleared_but_borderline": int((clear & y & lab.borderline.values).sum()) if "borderline" in lab else None}


oof = pd.read_csv(OUT / "oof_cnn_recordings.csv")[["file", "cnn_oof"]]
cv_rec = rec[train].merge(oof, on="file")
# borderline band: scores between the 97%-sensitivity line and the refer line, chosen on cross-validation
cv_kids_all = cv_rec.groupby("patient_id").cnn_oof.max().to_frame().join(meta.Murmur)
lab = cv_kids_all[cv_kids_all.Murmur.isin(["Present", "Absent"])]
TAU_LO = M.threshold_for_sensitivity(lab.cnn_oof.values, (lab.Murmur == "Present").astype(int).values, 0.97)
cv_v2 = child_decisions(cv_rec, "cnn_oof", tau_lo=TAU_LO)
cv_v1 = v1_decisions(cv_rec, "cnn_oof")
cv_v2_1site = child_decisions(cv_rec, "cnn_oof", tau_lo=TAU_LO, min_sites=1)
cv_v2b = child_decisions(cv_rec, "cnn_oof", tau_lo=TAU_LO, keep_v1_quality=True)
# Pre-stated choice on cross-validation: fewest murmurs cleared; ties broken by fewer re-records.
cands = {"v2": cv_v2, "v2b (v2 + v1 quality condition)": cv_v2b}
def _key(k):
    d = cands[k]; lab_ = d[d.Murmur == "Present"]
    return ((lab_.decision == "No murmur found").sum(), (d.decision == "Re-record").mean())
CHOSEN = min(cands, key=_key)
print("rule chosen on CV:", CHOSEN, {k: _key(k) for k in cands})

test_scores = pd.read_csv(OUT / "test_recordings_scored.csv")[["file", "cnn"]]
te_rec = rec[~train].merge(test_scores, on="file")
te_v2 = child_decisions(te_rec, "cnn", tau_lo=TAU_LO, keep_v1_quality=CHOSEN.startswith("v2b"))
te_v1 = v1_decisions(te_rec, "cnn")

# ------------------------------------------------------------------ 4. Dhaka: same rule, plus the OOD rate
dh = None
bmd = Path(os.environ.get("HRIDOY_BMDHS_DIR", "/content/BMD-HS-Dataset"))
if (bmd / "train.csv").exists():
    lab_b = pd.read_csv(bmd / "train.csv")
    drows = []
    SITE = {"Mit": "MV", "Tri": "TV", "Pul": "PV", "Aor": "AV"}
    for _, p in lab_b.iterrows():
        for k in range(1, 9):
            name = p[f"recording_{k}"]
            x = dsp.load_wav(bmd / "train" / f"{name}.wav")
            spec = dsp.log_spectrogram(x)
            _, emb, probs = cam_and_embedding(model, spec)
            ck = gate.signal_checks(x)
            q = dsp.quality_index(x)
            ok, why = gate.site_status(ck, q, TH)
            drows.append({"patient_id": p["patient_id"], "location": SITE[name.split("_")[3]], "score": float(probs.mean()),
                          "quality": q, "usable": ok, "reason": why,
                          "ood": bool(np.sqrt(lw.mahalanobis(emb[None]))[0] > OOD_TH)})
    dr = pd.DataFrame(drows)
    labs = lab_b.set_index("patient_id")
    dk = []
    for pid, g in dr.groupby("patient_id"):
        u = g[g.usable]
        if (u.score >= TAU).any():
            d = "Refer"
        elif len(u) < 2 or ((~g.usable) & (g.score >= TAU)).any():
            d = "Re-record"
        else:
            d = "No murmur found"
        dk.append({"patient_id": pid, "decision": d, "ood_any": bool(g.ood.any())})
    dk = pd.DataFrame(dk).set_index("patient_id").join(labs[["AS", "AR", "MR", "MS", "N"]])
    dk = dk[dk.N.notna()]
    dis = dk[["AS", "AR", "MR", "MS"]].sum(axis=1) > 0
    dh = {"recordings": int(len(dr)), "ood_rate_recordings": float(dr.ood.mean()),
          "unusable_rate_recordings": float((~dr.usable).mean()), "reasons": dr.reason.value_counts().to_dict(),
          "decisions_disease": dk[dis].decision.value_counts().to_dict(), "decisions_normal": dk[~dis].decision.value_counts().to_dict(),
          "patients_with_any_ood_site": float(dk.ood_any.mean())}

# OOD under the stress test's damage (does the flag notice a bad microphone or noise?)
def ood_rate_under(transform):
    flags = []
    for f in rec.loc[~train, "file"]:
        x = transform(dsp.load_wav(os.path.join(C.DATA_DIR, f)))
        _, emb, _ = cam_and_embedding(model, dsp.log_spectrogram(x))
        flags.append(np.sqrt(lw.mahalanobis(emb[None]))[0] > OOD_TH)
    return float(np.mean(flags))


rng = np.random.default_rng(C.SEED)
def noise0(x):
    n = rng.standard_normal(len(x)); return x + n * np.sqrt(np.var(x) / np.var(n))
def hum0(x):
    tt = np.arange(len(x)) / C.SR; h = sum(np.sin(2 * np.pi * 50 * k * tt) / k for k in (1, 2, 3)); return x + h * np.sqrt(np.var(x) / np.var(h))
ood_stress = {"clean test recordings": float(rec.loc[~train, "ood"].mean()),
              "white noise, SNR 0 dB": ood_rate_under(noise0), "50 Hz hum, SNR 0 dB": ood_rate_under(hum0)}
print("OOD rates:", ood_stress, "Dhaka:", dh and dh["ood_rate_recordings"])

# ------------------------------------------------------------------ 5. heart-cycle segmentation, trained on training recordings
seg_rows = [i for i in range(len(rec)) if rec.at[i, "has_tsv"]]
Xtr, ytr, runs = [], [], {k: [] for k in range(4)}
rng2 = np.random.default_rng(C.SEED)
for i in seg_rows:
    if not train[i]:
        continue
    spec = bank.get(i)
    labs_f = segment.labels_from_tsv(os.path.join(C.DATA_DIR, rec.at[i, "file"][:-4] + ".tsv"), spec.shape[1])
    keep = np.where(labs_f >= 0)[0]
    if len(keep) == 0:
        continue
    sel = rng2.choice(keep, size=min(80, len(keep)), replace=False)
    Xtr.append(segment.frame_features(spec)[sel]); ytr.append(labs_f[sel])
    lf = labs_f[keep]
    b = np.flatnonzero(np.diff(lf) != 0) + 1
    for seg_ in np.split(lf, b):
        runs[int(seg_[0])].append(len(seg_))
Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
clf = LogisticRegression(max_iter=400, C=0.5).fit(Xtr, ytr)
dur = np.array([np.mean(runs[k]) for k in range(4)])
prior = np.bincount(ytr, minlength=4) / len(ytr)
SEG = {"W": clf.coef_.T.astype(np.float64), "b": clf.intercept_.astype(np.float64), "log_prior": np.log(prior),
       "log_stay": np.log(1 - 1 / dur), "log_move": np.log(1 / dur)}
acc_n = acc_k = 0
per_state = np.zeros((4, 2))
hr_err = []
for i in seg_rows:
    if train[i]:
        continue
    spec = bank.get(i)
    labs_f = segment.labels_from_tsv(os.path.join(C.DATA_DIR, rec.at[i, "file"][:-4] + ".tsv"), spec.shape[1])
    path = segment.decode(spec, SEG)
    k = labs_f >= 0
    acc_k += int((path[k] == labs_f[k]).sum()); acc_n += int(k.sum())
    for s in range(4):
        per_state[s] += [((path == s) & (labs_f == s)).sum(), (labs_f == s).sum()]
    hr_true = segment.heart_rate(np.where(k, labs_f, -9))
    hr_pred = segment.heart_rate(path)
    if hr_true and hr_pred:
        hr_err.append(abs(hr_true - hr_pred))
seg_eval = {"test_recordings": int(sum(1 for i in seg_rows if not train[i])), "frame_accuracy": acc_k / acc_n,
            "recall_by_state": {segment.STATES[s]: float(per_state[s, 0] / per_state[s, 1]) for s in range(4)},
            "heart_rate_mae_bpm": float(np.mean(hr_err)), "heart_rate_within_5bpm": float(np.mean(np.array(hr_err) <= 5)),
            "mean_state_duration_ms": {segment.STATES[s]: float(dur[s] * C.HOP / C.SR * 1000) for s in range(4)}}
print("segmentation:", seg_eval)

# ------------------------------------------------------------------ 6. where does the CNN listen? (test recordings, annotated)
cam_rows = []
for i, cam in cams.items():
    if train[i]:
        continue
    lf = segment.labels_from_tsv(os.path.join(C.DATA_DIR, rec.at[i, "file"][:-4] + ".tsv"), cam.shape[1])
    k = lf >= 0
    mass = cam[:, k].sum()
    if mass <= 0:
        continue
    row = {"site_murmur": rec.at[i, "site_murmur"], "patient_id": rec.at[i, "patient_id"]}
    for s in range(4):
        row[f"cam_{segment.STATES[s]}"] = float(cam[:, k][:, lf[k] == s].sum() / mass)
        row[f"time_{segment.STATES[s]}"] = float((lf[k] == s).mean())
    hi = 8                                          # rows from 8 up = bins >= 10 = above ~156 Hz
    row["cam_above_150hz"] = float(cam[hi:, k].sum() / mass)
    cam_rows.append(row)
cr = pd.DataFrame(cam_rows)
cr["sys_dia_ratio"] = (cr.cam_systole / cr.time_systole) / (cr.cam_diastole / cr.time_diastole)
ratio = {}
for lab_ in ["Present", "Absent"]:
    v = np.log(cr.loc[cr.site_murmur == lab_, "sys_dia_ratio"].replace([np.inf, 0], np.nan).dropna().values)
    lo, hi = M.bootstrap(lambda i: float(np.exp(v[i].mean())), len(v))
    ratio[lab_] = {"geometric_mean": float(np.exp(v.mean())), "ci": [lo, hi], "n": int(len(v))}
print("CAM systole/diastole intensity ratio:", ratio)
timing = (cr.groupby("site_murmur")[[c for c in cr.columns if c.startswith(("cam_", "time_"))]].mean()
          .loc[["Present", "Absent"]].round(4).to_dict(orient="index"))
grades = meta["Systolic murmur grading"]
cr["timing"] = cr.patient_id.map(meta["Systolic murmur timing"]) if "Systolic murmur timing" in meta else None
print("CAM timing:", timing)

# ------------------------------------------------------------------ 7. can the audio verify the site tag?
four = rec.location.isin(C.SITES).values & train
gkf = GroupKFold(n_splits=5)
pred = np.empty(four.sum(), dtype=object)
Xs, ys, gs = E[four], rec.location.values[four], rec.patient_id.values[four]
for tr, va in gkf.split(Xs, ys, gs):
    pred[va] = LogisticRegression(max_iter=1000, C=0.5).fit(Xs[tr], ys[tr]).predict(Xs[va])
site_acc = float((pred == ys).mean())
proba = np.zeros((four.sum(), 4))
for tr, va in gkf.split(Xs, ys, gs):
    m_ = LogisticRegression(max_iter=1000, C=0.5).fit(Xs[tr], ys[tr])
    proba[va] = m_.predict_proba(Xs[va])[:, [list(m_.classes_).index(c) for c in C.SITES]]
top = proba.max(axis=1); toplab = np.array(C.SITES)[proba.argmax(axis=1)]
conf = {}
for cut in (0.6, 0.7, 0.8):
    sel = top >= cut
    conf[str(cut)] = {"share_of_recordings": float(sel.mean()), "accuracy": float((toplab[sel] == ys[sel]).mean()) if sel.any() else None}
# A mismatch warning is only worth showing if, when it is confident, it is right most of the time.
WARN_CUT = next((float(c) for c in ("0.6", "0.7", "0.8") if conf[c]["accuracy"] and conf[c]["accuracy"] >= 0.85 and conf[c]["share_of_recordings"] >= 0.05), None)
full = LogisticRegression(max_iter=1000, C=0.5).fit(Xs, ys)
order = [list(full.classes_).index(c) for c in C.SITES]
SITE_CLF = {"W": full.coef_[order].T.tolist(), "b": full.intercept_[order].tolist(), "sites": C.SITES, "warn_at": WARN_CUT}
site_check = {"cv_accuracy": site_acc, "chance": 0.25,
              "per_site_recall": {s_: float((pred[ys == s_] == s_).mean()) for s_ in C.SITES},
              "confident_predictions": conf, "warning_threshold": WARN_CUT,
              "shipped": "as a soft warning only when confident" if WARN_CUT else "no"}
print("site verification:", site_check)

# ------------------------------------------------------------------ 8. subgroup error audit (version 2, test)
def audit(kids):
    rows_ = []
    k = kids.copy()
    k["grade"] = np.where(k.Murmur == "Present", k["Systolic murmur grading"].fillna("diastolic only"), "no murmur")
    k["age"] = k["Age"].fillna("Not recorded")
    for col, nice in [("grade", "Murmur grade"), ("age", "Age group"), ("Most audible location", "Loudest site"),
                      ("Campaign", "Campaign")]:
        for val, g in k.groupby(col):
            pos, neg = g[g.Murmur == "Present"], g[g.Murmur == "Absent"]
            rows_.append({"factor": nice, "group": str(val), "children": int(len(g)), "murmur": int(len(pos)),
                          "missed (cleared)": int((pos.decision == "No murmur found").sum()),
                          "murmur sent to re-record": int((pos.decision == "Re-record").sum()),
                          "no murmur": int(len(neg)), "false referrals": int((neg.decision == "Refer").sum()),
                          "re-record rate": float((g.decision == "Re-record").mean())})
    return pd.DataFrame(rows_)


aud = audit(te_v2)
aud.round(3).to_csv(OUT / "v2_error_audit_test.csv", index=False)

# ------------------------------------------------------------------ 9. save results and the browser parameters
res = {"note": "Version-2 rule. Thresholds fit on training recordings or cross-validation. The locked test set had "
               "already been opened once for version 1, so test results here are secondary.",
       "gate_thresholds": TH, "tau": TAU, "tau_borderline": TAU_LO, "ood_threshold": OOD_TH,
       "rule_chosen_on_cv": CHOSEN,
       "cv": {"v1": summarize(cv_v1.assign(borderline=False)), "v2": summarize(cv_v2),
              "v2b": summarize(cv_v2b), "v2_min_one_site": summarize(cv_v2_1site)},
       "test": {"v1": summarize(te_v1.assign(borderline=False)), "v2": summarize(te_v2)},
       "test_v2_reasons": te_v2.why.value_counts().to_dict(),
       "unusable_recordings_test": rec.loc[~train, "reason"].value_counts().to_dict(),
       "ood": {**ood_stress, "dhaka": dh}, "segmentation": seg_eval,
       "cam_timing_test": timing, "cam_systole_diastole_ratio": ratio, "cam_recordings": int(len(cr)), "site_verification": site_check,
       "audit_test": aud.to_dict(orient="records")}
with open(OUT / "v2_safety.json", "w") as fh:
    json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
te_v2.reset_index().to_csv(OUT / "v2_test_children.csv", index=False)
rec[["file", "patient_id", "location", "split", "quality", "clip_rate", "band_ratio", "snr_db", "usable", "reason",
     "ood_dist", "ood"]].round(5).to_csv(OUT / "v2_recording_checks.csv", index=False)

web = {"gate": TH, "sos": gate.SOS.tolist(), "tau_borderline": TAU_LO,
       "ood": {"mean": lw.location_.tolist(), "precision": lw.precision_.tolist(), "threshold": OOD_TH},
       "seg": {k: np.asarray(v).tolist() for k, v in SEG.items()}, "min_sites": 2,
       "keep_v1_quality": CHOSEN.startswith("v2b"), "q_gate": rule["q_gate"], "site_clf": SITE_CLF}
with open(ROOT / "docs" / "safety.json", "w") as fh:
    json.dump(web, fh)
print(json.dumps({k: res[k] for k in ["cv", "test", "test_v2_reasons", "segmentation", "cam_timing_test",
                                      "site_verification"]}, indent=1, default=float))
print(f"done in {time.time() - t0:.0f}s")
