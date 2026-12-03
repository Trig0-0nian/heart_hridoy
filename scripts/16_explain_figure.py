"""Figure for the README: what the network looks at, next to the heart cycle.

For two demo children from the locked test set (one murmur caught, one soft murmur missed) it draws the
first 10 s of one site: waveform, spectrogram with the class activation map on top, the heart-cycle labels
from the segmenter, and the expert's heart-cycle labels from the CirCor .tsv file underneath.

    python scripts/16_explain_figure.py   ->  results/figures/explain_example.png
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.io import wavfile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp, segment  # noqa: E402
from hridoy.explain import cam_and_embedding  # noqa: E402
from hridoy.model import MurmurCNN  # noqa: E402

CASES = [("caught", "Murmur caught (grade II/VI)"), ("missed", "Soft murmur missed (grade I/VI)")]
MIN_LABELLED = 300        # frames with expert heart-cycle labels needed in the clip
STATE_COLORS = ["#16181d", "#c26a00", "#7a808a", "#e6e8ec"]          # S1, systole, S2, diastole
SECONDS = 10

model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
model.eval()
safety = json.load(open(ROOT / "docs" / "safety.json"))
seg = {k: np.array(v) for k, v in safety["seg"].items()}
examples = {e["key"]: e for e in json.load(open(ROOT / "docs" / "examples.json"))}

fig, axes = plt.subplots(len(CASES), 1, figsize=(11, 3.4 * len(CASES)), dpi=150)
cmap_state = ListedColormap(STATE_COLORS)

def load_site(pid, site):
    stem = os.path.join(C.DATA_DIR, "training_data", f"{pid}_{site}")
    if not os.path.exists(stem + ".wav"):
        return None
    sr, raw = wavfile.read(stem + ".wav")
    x = (raw.astype(np.float64) / 32768.0)[: SECONDS * C.SR]
    spec = dsp.log_spectrogram(x)
    expert = segment.labels_from_tsv(stem + ".tsv", spec.shape[1]) if os.path.exists(stem + ".tsv") else np.full(spec.shape[1], -1)
    cam, _, probs = cam_and_embedding(model, spec)
    return dict(site=site, x=x, spec=spec, expert=expert, cam=cam, score=float(probs.mean()))


for ax, (key, title) in zip(np.atleast_1d(axes), CASES):
    pid = examples[key]["patient_id"]
    # the site with the highest murmur score among sites whose first 10 s carry expert heart-cycle labels
    cands = [c for c in (load_site(pid, s) for s in ["AV", "PV", "TV", "MV"]) if c is not None and (c["expert"] >= 0).sum() >= MIN_LABELLED]
    c = max(cands, key=lambda c: c["score"])
    site, x, spec, expert, cam = c["site"], c["x"], c["spec"], c["expert"], c["cam"]
    n = spec.shape[1]
    path = segment.decode(spec, seg)
    lab = expert >= 0
    agree = float(np.mean(path[lab] == expert[lab]))

    t_end = n * C.HOP / C.SR
    # spectrogram rows 0..47 (low to high frequency) occupy y in [0, 48]; bands sit below
    ax.imshow(spec, origin="lower", aspect="auto", cmap="Greys", extent=[0, t_end, 0, 48],
              vmin=np.percentile(spec, 40), vmax=np.percentile(spec, 99.7))
    cm = cam / (cam.max() + 1e-9)
    rgba = np.zeros(cm.shape + (4,))
    rgba[..., 0] = 0.85; rgba[..., 1] = 0.1; rgba[..., 2] = 0.15; rgba[..., 3] = 0.65 * cm ** 1.3
    ax.imshow(rgba, origin="lower", aspect="auto", extent=[0, t_end, 0, 48])
    wav_t = np.arange(len(x)) / C.SR
    ax.plot(wav_t, 56 + 6 * x / (np.abs(x).max() + 1e-9), lw=0.4, color="#333")
    ax.imshow(path[None, :], aspect="auto", cmap=cmap_state, vmin=0, vmax=3, extent=[0, t_end, -5, -1.5])
    ex = np.ma.masked_less(expert, 0)
    ax.imshow(ex[None, :], aspect="auto", cmap=cmap_state, vmin=0, vmax=3, extent=[0, t_end, -9.5, -6])
    ax.set_ylim(-10, 63)
    ax.set_yticks([-3.25, -7.75, 8, 24, 40, 56])
    ax.set_yticklabels(["segmenter", "expert", "150 Hz", "400 Hz", "650 Hz", "waveform"], fontsize=8)
    ax.set_xlabel("seconds", fontsize=9)
    ax.set_title(f"{title}: test child {pid}, {site} site. Murmur score {c['score']:.2f}; "
                 f"segmenter matches the expert on {agree:.0%} of {lab.sum()} labelled frames", fontsize=10, loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE_COLORS] + [plt.Rectangle((0, 0), 1, 1, color=(0.85, 0.1, 0.15, 0.6))]
fig.legend(handles, segment.STATES + ["where the network looks (CAM)"], loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1))
out = ROOT / "results" / "figures" / "explain_example.png"
fig.savefig(out)
print("wrote", out.relative_to(ROOT))
