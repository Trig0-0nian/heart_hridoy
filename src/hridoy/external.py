"""Shared tools for external tests: load any-rate audio, score it with the frozen model, and report
metrics with intervals. Nothing here is fitted on external data except the optional, cross-validated
re-setting of the threshold, which is always reported separately from the frozen result."""
import json
from math import gcd
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedKFold

from . import config as C, dsp, metrics as M
from .model import MurmurCNN

ROOT = Path(__file__).resolve().parents[2]


def frozen():
    model = MurmurCNN()
    model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
    model.eval()
    rule = json.load(open(ROOT / "results" / "decision_rule.json"))
    return model, rule["tau_cnn"], rule["q_gate"]


def load_any(path):
    """Read a 16-bit WAV at any sample rate and resample it to 4 kHz."""
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float64) / (32768.0 if x.dtype == np.int16 else 1.0)
    if sr != C.SR:
        g = gcd(C.SR, sr)
        x = resample_poly(x, C.SR // g, sr // g)
    return x


@torch.no_grad()
def score(model, x):
    w = torch.from_numpy(dsp.windows(dsp.log_spectrogram(x))[:, None])
    return float(torch.sigmoid(model(w)).mean()), dsp.quality_index(x)


def report(s, y, q, tau, q_gate, seed=C.SEED):
    """Frozen-line metrics, AUROC with bootstrap CI, re-record rate, and a cross-validated local line."""
    s, y, q = np.asarray(s), np.asarray(y), np.asarray(q)
    r = M.sens_spec((s >= tau).astype(int), y)
    r["n"], r["positives"] = int(len(y)), int(y.sum())
    r["auroc"] = M.auroc(s, y)
    r["auroc_ci"] = M.bootstrap(lambda i: M.auroc(s[i], y[i]) if len(set(y[i])) == 2 else None, len(y), seed=seed)
    r["sensitivity_ci"] = M.wilson(r["tp"], r["tp"] + r["fn"])
    r["specificity_ci"] = M.wilson(r["tn"], r["tn"] + r["fp"])
    rerec = (s < tau) & (q < q_gate)
    r["rerecord_rate"] = float(rerec.mean())
    r["positives_caught_incl_rerecord"] = int(((s >= tau) | rerec)[y == 1].sum())
    if y.sum() >= 10 and (y == 0).sum() >= 10:
        pred = np.zeros(len(y), dtype=int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(s, y):
            pred[te] = (s[te] >= M.threshold_for_sensitivity(s[tr], y[tr], 0.80)).astype(int)
        loc = M.sens_spec(pred, y)
        loc["sensitivity_ci"] = M.wilson(loc["tp"], loc["tp"] + loc["fn"])
        loc["specificity_ci"] = M.wilson(loc["tn"], loc["tn"] + loc["fp"])
        r["local_line_cv80"] = loc
    return r
