"""Step 8: stress test. How does the frozen model behave when the recording gets worse in the ways a
cheap stethoscope, a noisy clinic or a hurried health worker would make it worse?

Every condition is applied to the raw audio of the LOCKED TEST children, then the normal pipeline runs
with the frozen threshold and re-record rule. Noise uses a fixed seed per recording.

    python scripts/08_stress_test.py
"""
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp, metrics as M  # noqa: E402
from hridoy.model import MurmurCNN  # noqa: E402

OUT, FIG = ROOT / "results", ROOT / "results" / "figures"
rule = json.load(open(OUT / "decision_rule.json"))
TAU, QG = rule["tau_cnn"], rule["q_gate"]
model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
model.eval()

rec = pd.read_csv(ROOT / "cache" / "recordings.csv")
rec = rec[rec.split == "test"].reset_index(drop=True)
meta = pd.read_csv(ROOT / "cache" / "meta.csv").set_index("Patient ID")
audio = [dsp.load_wav(os.path.join(C.DATA_DIR, f)) for f in rec.file]


def add_noise(x, snr_db, kind, seed):
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(len(x))
    if kind == "pink":                       # 1/f noise: rumble from handling and the body
        f = np.fft.rfftfreq(len(x), 1 / C.SR)
        spec = np.fft.rfft(n) / np.sqrt(np.maximum(f, 1.0))
        n = np.fft.irfft(spec, len(x))
    if kind == "hum":                        # 50 Hz mains hum and harmonics (Bangladesh grid is 50 Hz)
        t = np.arange(len(x)) / C.SR
        n = sum(np.sin(2 * np.pi * 50 * h * t + rng.uniform(0, 6.28)) / h for h in (1, 2, 3))
    px, pn = np.mean((x - x.mean()) ** 2), np.mean(n ** 2)
    return x + n * np.sqrt(px / (pn * 10 ** (snr_db / 10)))


def butter(x, kind, fc, order=2):
    sos = signal.butter(order, fc, btype=kind, fs=C.SR, output="sos")
    return signal.sosfilt(sos, x)


def clip(x, frac):
    a = frac * np.max(np.abs(x))
    return np.clip(x, -a, a)


CONDITIONS = [("Clean (reference)", "clean", None)]
CONDITIONS += [(f"White noise, SNR {s} dB", "white", s) for s in (20, 10, 5, 0, -5)]
CONDITIONS += [(f"Rumble (pink) noise, SNR {s} dB", "pink", s) for s in (10, 0, -10)]
CONDITIONS += [(f"50 Hz mains hum, SNR {s} dB", "hum", s) for s in (10, 0, -10)]
CONDITIONS += [(f"Cheap mic: low cut at {f} Hz", "highpass", f) for f in (100, 150, 200, 300)]
CONDITIONS += [(f"Muffled: high cut at {f} Hz", "lowpass", f) for f in (500, 300)]
CONDITIONS += [(f"Clipping at {int(p * 100)}% of peak", "clip", p) for p in (0.3, 0.1)]
CONDITIONS += [(f"Only the first {s} s", "length", s) for s in (4, 6, 8, 10, 15)]
CONDITIONS += [(f"Volume x{g:g}", "gain", g) for g in (0.1, 0.3, 3.0)]


def transform(x, kind, v, seed):
    if kind == "clean":
        return x
    if kind in ("white", "pink", "hum"):
        return add_noise(x, v, kind, seed)
    if kind == "highpass":
        return butter(x, "highpass", v)
    if kind == "lowpass":
        return butter(x, "lowpass", v, order=4)
    if kind == "clip":
        return clip(x, v)
    if kind == "length":
        return x[: int(v * C.SR)]
    if kind == "gain":                       # quieter or louder stethoscope, kept inside 16-bit range
        y = x * v
        return np.clip(np.round(y * 32768), -32768, 32767) / 32768
    raise ValueError(kind)


@torch.no_grad()
def score_all(xs):
    specs = [dsp.windows(dsp.log_spectrogram(x)) for x in xs]
    sizes = [len(s) for s in specs]
    allw = torch.from_numpy(np.concatenate(specs)[:, None])
    p = torch.cat([torch.sigmoid(model(allw[i:i + 512])) for i in range(0, len(allw), 512)]).numpy()
    out, k = [], 0
    for n in sizes:
        out.append(float(p[k:k + n].mean()))
        k += n
    return np.array(out), np.array([dsp.quality_index(x) for x in xs])


def child_metrics(r):
    g = r.groupby("patient_id")
    kids = pd.DataFrame({"score": g.score.max(), "quality": g.quality.max()}).join(meta["Murmur"])
    lab = kids[kids.Murmur.isin(["Present", "Absent"])]
    y = (lab.Murmur == "Present").astype(int).values
    s = lab.score.values
    ss = M.sens_spec((s >= TAU).astype(int), y)
    dec = np.where(kids.score >= TAU, "Refer", np.where(kids.quality < QG, "Re-record", "No murmur found"))
    rr = (dec == "Re-record").mean()
    missed_rescued = int(((kids.Murmur == "Present") & (dec == "Re-record")).sum())
    return {"auroc": M.auroc(s, y), "sensitivity": ss["sensitivity"], "specificity": ss["specificity"],
            "rerecord_rate": float(rr), "murmurs_sent_to_rerecord": missed_rescued,
            "median_quality": float(kids.quality.median())}


t0 = time.time()
results = []
for name, kind, v in CONDITIONS:
    xs = [transform(x, kind, v, seed=C.SEED + i) for i, x in enumerate(audio)]
    s, q = score_all(xs)
    r = rec[["patient_id", "location"]].copy()
    r["score"], r["quality"] = s, q
    results.append({"condition": name, "kind": kind, "value": v, **child_metrics(r)})
    print(f"{name:34s} AUROC {results[-1]['auroc']:.3f}  sens {results[-1]['sensitivity']:.3f}  "
          f"spec {results[-1]['specificity']:.3f}  re-record {results[-1]['rerecord_rate']:.2f}  ({time.time() - t0:.0f}s)")

# fewer sites: what if the health worker can only record one or two sites?
clean_s, clean_q = score_all(audio)
base = rec[["patient_id", "location"]].copy()
base["score"], base["quality"] = clean_s, clean_q
for sites in (["AV"], ["PV"], ["TV"], ["MV"], ["PV", "TV"], ["AV", "MV"], ["PV", "MV"]):
    r = base[base.location.isin(sites)]
    m = child_metrics(r)
    m.update({"condition": "Only " + " + ".join(sites), "kind": "sites", "value": len(sites),
              "children_with_these_sites": int(r.patient_id.nunique())})
    results.append(m)
    print(f"{m['condition']:34s} AUROC {m['auroc']:.3f}  sens {m['sensitivity']:.3f}  spec {m['specificity']:.3f}")

# Which two sites, if only two? Chosen on cross-validation (out-of-fold scores), then checked on test.
oof = pd.read_csv(OUT / "oof_cnn_recordings.csv").rename(columns={"cnn_oof": "score"})
pairs = []
for a, b in [("AV", "PV"), ("AV", "TV"), ("AV", "MV"), ("PV", "TV"), ("PV", "MV"), ("TV", "MV")]:
    m = child_metrics(oof[oof.location.isin([a, b])])
    pairs.append({"pair": f"{a} + {b}", "cv_auroc": m["auroc"], "cv_sensitivity": m["sensitivity"],
                  "cv_specificity": m["specificity"]})
best = max(pairs, key=lambda d: d["cv_auroc"])
r = base[base.location.isin(best["pair"].split(" + "))]
best_test = child_metrics(r)
site_choice = {"pairs_cv": pairs, "best_pair_by_cv": best["pair"], "best_pair_test": best_test}
print("best pair on CV:", best["pair"], "-> test AUROC", round(best_test["auroc"], 3))

df = pd.DataFrame(results)
df.round(4).to_csv(OUT / "stress_test.csv", index=False)
with open(OUT / "stress_test.json", "w") as fh:
    json.dump({"frozen_rule": {"tau": TAU, "q_gate": QG}, "test_children": int(rec.patient_id.nunique()),
               "conditions": results, "two_site_choice": site_choice}, fh, indent=1, default=float)

# ---------- figure: small multiples, one shared 0-1 axis ----------
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "xtick.color": INK2, "ytick.color": INK2})
clean = df.iloc[0]
panels = [("white", "White noise (SNR, dB)", True), ("hum", "50 Hz hum (SNR, dB)", True),
          ("highpass", "Cheap mic low cut (Hz)", False), ("length", "Recording length (s)", False)]
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
for ax, (kind, label, rev) in zip(axes, panels):
    d = df[df.kind == kind].sort_values("value", ascending=not rev)
    xs = list(d.value)
    for col, key, nm in [(BLUE, "sensitivity", "Sensitivity"), (ORANGE, "specificity", "Specificity")]:
        ax.plot(range(len(xs)), d[key], "-o", color=col, lw=2, ms=6, mec="white", mew=1.5, label=nm)
        ax.axhline(clean[key], color=col, lw=0.8, ls=":")
    ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs])
    ax.set_xlabel(label)
    ax.set_ylim(0, 1.02)
axes[0].set_ylabel("Locked test set")
axes[0].legend(frameon=False, loc="lower left", fontsize=9)
fig.suptitle("Stress test: dotted lines are clean audio; frozen threshold throughout", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "stress_test.png", dpi=200); plt.close(fig)
print(f"done in {time.time() - t0:.0f}s")
