"""Checks that run in seconds without the datasets: the split cannot leak, the signal code behaves,
the metrics match their formulas, the decision rule is safe, the browser matches Python, and the
README quotes the numbers that are actually in results/.

    pytest -q
"""
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp, metrics as M  # noqa: E402
from hridoy.model import MurmurCNN  # noqa: E402

RES = ROOT / "results"


def heartbeat(seconds=12, bpm=90, murmur=False, seed=0):
    """Synthetic heart sound: S1/S2 bursts at a regular rate, optional noisy systolic murmur."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * C.SR)) / C.SR
    x = 0.01 * rng.standard_normal(len(t))
    period = 60 / bpm
    for b in np.arange(0, seconds, period):
        for off, f, amp in [(0.0, 60, 1.0), (0.3 * period, 90, 0.7)]:
            m = (t >= b + off) & (t < b + off + 0.08)
            x[m] += amp * np.sin(2 * np.pi * f * (t[m] - b - off)) * np.hanning(m.sum())
        if murmur:
            m = (t >= b + 0.08) & (t < b + 0.3 * period)
            x[m] += 0.25 * rng.standard_normal(m.sum())
    return x


# ---------------- split ----------------
def test_split_has_no_leak_and_matches_fingerprint():
    s = pd.read_csv(ROOT / "splits" / "patient_split.csv")
    assert len(s) == 942 and s["Patient ID"].is_unique
    tr, te = set(s[s.split == "train"].group), set(s[s.split == "test"].group)
    assert not tr & te
    for k in range(C.N_CV_FOLDS):
        a = set(s[s.cv_fold == k].group)
        b = set(s[(s.split == "train") & (s.cv_fold != k)].group)
        assert not a & b
    ids = sorted(s[s.split == "test"]["Patient ID"].astype(int))
    assert hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16] == "b6bff9b87ac6ebe9"
    assert (s.groupby("group").split.nunique() == 1).all()


# ---------------- signal ----------------
def test_spectrogram_shape_and_standardisation():
    s = dsp.log_spectrogram(heartbeat())
    assert s.shape[0] == C.N_BINS and s.dtype == np.float32
    assert abs(float(s.mean())) < 1e-3 and abs(float(s.std()) - 1) < 1e-2


def test_gain_does_not_change_the_spectrogram():
    x = heartbeat()
    # nearly exact: only the tiny log offset (1e-10) makes very quiet audio differ slightly
    assert np.abs(dsp.log_spectrogram(x) - dsp.log_spectrogram(0.5 * x)).max() < 0.02


def test_windows_cover_and_pad():
    w = dsp.windows(dsp.log_spectrogram(heartbeat(seconds=12)))
    assert w.shape[1:] == (C.N_BINS, C.WIN_FRAMES) and len(w) == 5     # 597 frames -> starts 0..400
    short = dsp.windows(dsp.log_spectrogram(heartbeat(seconds=2)))
    assert short.shape == (1, C.N_BINS, C.WIN_FRAMES)


def test_quality_prefers_a_regular_beat_over_noise():
    rng = np.random.default_rng(1)
    q_beat, q_noise = dsp.quality_index(heartbeat()), dsp.quality_index(rng.standard_normal(12 * C.SR))
    assert 0 <= q_noise < q_beat <= 1


# ---------------- model and rule ----------------
def test_frozen_model_loads_and_scores():
    m = MurmurCNN()
    m.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
    m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(torch.from_numpy(dsp.windows(dsp.log_spectrogram(heartbeat()))[:, None])))
    assert p.shape == (5,) and bool(((p >= 0) & (p <= 1)).all())
    assert sum(x.numel() for x in m.parameters()) == 46609


def test_decision_rule_is_frozen_and_safe():
    r = json.load(open(RES / "decision_rule.json"))
    assert abs(r["tau_cnn"] - 0.5284) < 1e-3 and abs(r["q_gate"] - 0.3384) < 1e-3
    assert r["chosen_on"].startswith("out-of-fold")
    t = pd.read_csv(RES / "test_children.csv")
    # bad audio can never hide a referral: every child above the line is referred, whatever the quality
    assert (t.loc[t.score >= r["tau_cnn"], "decision"] == "Refer").all()
    assert (t.loc[(t.score < r["tau_cnn"]) & (t.quality < r["q_gate"]), "decision"] == "Re-record").all()


# ---------------- metrics ----------------
def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.random(300) + y * 0.5
    thr = M.threshold_for_sensitivity(s, y, 0.9)
    assert (s[y == 1] >= thr).mean() >= 0.9


def test_cost_model_matches_physionet_formula():
    abnormal = np.array([1] * 30 + [0] * 70, bool)
    # refer everyone: algorithm 10 + expert cost at full referral (10,000 per child) + treatment for the 30%
    assert M.outcome_cost(np.ones(100, bool), abnormal) == pytest.approx(10 + 10000 + 0.3 * 10000)
    # refer no one: algorithm 10 + expert 25 + missed 30% at 50,000
    assert M.outcome_cost(np.zeros(100, bool), abnormal) == pytest.approx(10 + 25 + 0.3 * 50000)


def test_weighted_accuracy_and_wilson():
    assert M.weighted_accuracy(["Present", "Absent", "Unknown"], ["Present", "Absent", "Unknown"]) == 1.0
    lo, hi = M.wilson(39, 45)
    assert lo < 39 / 45 < hi and round(lo, 3) == 0.738 and round(hi, 3) == 0.937


# ---------------- browser parity ----------------
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_browser_code_matches_python_on_synthetic_audio():
    x = heartbeat(seconds=15, murmur=True)
    pcm = np.clip(np.round(x / np.abs(x).max() * 20000), -32768, 32767).astype(np.int16)
    xf = pcm.astype(np.float64) / 32768
    m = MurmurCNN()
    m.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
    m.eval()
    with torch.no_grad():
        py = float(torch.sigmoid(m(torch.from_numpy(dsp.windows(dsp.log_spectrogram(xf))[:, None]))).mean())
    js = r"""const H=require(process.argv[2]),fs=require('fs');const m=H.loadModel(JSON.parse(fs.readFileSync(process.argv[3])));
    const b=Buffer.from(fs.readFileSync(process.argv[4],'utf8'),'base64');const i=new Int16Array(b.buffer,b.byteOffset,b.length/2);
    const a=H.analyse(m,Float64Array.from(i,v=>v/32768));console.log(JSON.stringify([a.score,a.quality]));"""
    with tempfile.TemporaryDirectory() as d:
        Path(d, "r.js").write_text(js)
        Path(d, "pcm.b64").write_text(base64.b64encode(pcm.tobytes()).decode())
        out = subprocess.run(["node", f"{d}/r.js", str(ROOT / "docs" / "hridoy_core.js"), str(ROOT / "docs" / "model.json"),
                              f"{d}/pcm.b64"], capture_output=True, text=True, check=True).stdout
    js_score, js_q = json.loads(out)
    assert abs(js_score - py) < 1e-4 and abs(js_q - dsp.quality_index(xf)) < 1e-9


# ---------------- documentation matches results ----------------
def test_readme_quotes_the_real_numbers():
    t = json.load(open(RES / "test_metrics.json"))["held_out_test"]["cnn"]
    e = json.load(open(RES / "external_bmdhs.json"))["main"]
    readme = (ROOT / "README.md").read_text()
    for s in [f"{100 * t['sensitivity']:.1f}%", f"{100 * t['specificity']:.1f}%", f"{t['auroc']:.3f}", f"{e['auroc']:.3f}",
              f"{t['tp']} of {t['tp'] + t['fn']} murmurs"]:
        assert s in readme, s


# ---------------- safety layer (version 2) ----------------
SAFETY = json.load(open(ROOT / "docs" / "safety.json"))


def test_safety_thresholds_are_the_ones_fit_on_training():
    v2 = json.load(open(RES / "v2_safety.json"))
    assert SAFETY["gate"] == pytest.approx(v2["gate_thresholds"])
    assert SAFETY["tau_borderline"] == pytest.approx(v2["tau_borderline"]) and SAFETY["tau_borderline"] < v2["tau"]
    assert SAFETY["ood"]["threshold"] == pytest.approx(v2["ood_threshold"])


def test_gate_sends_back_clipped_and_noisy_audio():
    from hridoy import gate
    th = SAFETY["gate"]
    x = heartbeat(seconds=12)
    x = 0.5 * x / np.abs(x).max()
    assert gate.site_status(gate.signal_checks(x), dsp.quality_index(x), th) == (True, "ok")
    clipped = np.clip(8 * x, -0.5, 0.5)                                  # a saturated microphone
    assert gate.site_status(gate.signal_checks(clipped), dsp.quality_index(clipped), th)[1] == "clipped"
    noise = np.random.default_rng(1).standard_normal(len(x)) * 0.2       # steady hiss, no heartbeat
    assert not gate.site_status(gate.signal_checks(noise), dsp.quality_index(noise), th)[0]


def test_segmenter_only_moves_forward_through_the_heart_cycle():
    from hridoy import segment
    seg = {k: np.array(v) for k, v in SAFETY["seg"].items()}
    path = segment.decode(dsp.log_spectrogram(heartbeat(seconds=10)), seg)
    step = (np.diff(path.astype(int)) % 4)
    assert set(np.unique(step)) <= {0, 1}                                # S1 -> systole -> S2 -> diastole -> S1 only
    hr = segment.heart_rate(path)
    assert hr is None or 30 < hr < 250


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_v2_rule_can_ask_again_but_never_hides_a_referral():
    """Same cases through the browser rule: a clean high site always refers, noisy audio only ever turns an
    all-clear into a re-record."""
    js = r"""const H=require(process.argv[2]),S=JSON.parse(require('fs').readFileSync(process.argv[3]));
    const rule={tau:0.53}, site=(score,usable,quality=0.6)=>({a:{score,usable,quality,ood:false}});
    const cases={refer_despite_noise:[site(0.9,true),site(0.99,false),site(0.1,false)],
      few_sites:[site(0.1,true),site(0.2,false),site(0.1,false)], noisy_high:[site(0.1,true),site(0.2,true),site(0.8,false)],
      clear:[site(0.1,true),site(0.2,true),site(0.15,true)], borderline:[site(0.1,true),site(0.4,true)]};
    const out={};for(const k in cases){const r=H.decideChild(cases[k],rule,S);out[k]=[r.d,r.flags.borderline];}
    console.log(JSON.stringify(out));"""
    with tempfile.TemporaryDirectory() as d:
        Path(d, "r.js").write_text(js)
        out = json.loads(subprocess.run(["node", f"{d}/r.js", str(ROOT / "docs" / "hridoy_core.js"), str(ROOT / "docs" / "safety.json")],
                                        capture_output=True, text=True, check=True).stdout)
    assert out["refer_despite_noise"][0] == "Refer"
    assert out["few_sites"][0] == "Re-record" and out["noisy_high"][0] == "Re-record"
    assert out["clear"] == ["No murmur found", False] and out["borderline"] == ["No murmur found", True]


def test_onnx_export_matches_pytorch():
    o = json.load(open(RES / "onnx_check.json"))
    assert o["max_abs_diff_vs_pytorch"] < 1e-5 and o["windows_checked"] > 100
