"""Step 6: check that the browser code (docs/hridoy_core.js) gives the same answers as Python.
Runs both on 40 held-out test recordings (full length) and on the demo examples.
Needs Node.js; skipped with a message if it is not installed.

    python scripts/06_parity_check.py
"""
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp, gate, segment  # noqa: E402
from hridoy.explain import cam_and_embedding  # noqa: E402
from hridoy.model import MurmurCNN  # noqa: E402

if shutil.which("node") is None:
    print("Node.js not found, so I skip the browser parity check (results/parity_check.json keeps the last run).")
    sys.exit(0)

model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
model.eval()
rec = pd.read_csv(ROOT / "cache" / "recordings.csv")
sample = rec[rec.split == "test"].sample(40, random_state=C.SEED)

safety_path = ROOT / "docs" / "safety.json"
safety = json.load(open(safety_path)) if safety_path.exists() else None
items, py, pyx = [], [], []
with torch.no_grad():
    for _, r in sample.iterrows():
        sr, raw = wavfile.read(os.path.join(C.DATA_DIR, r["file"]))
        x = raw.astype(np.float64) / 32768.0
        spec = dsp.log_spectrogram(x)
        w = torch.from_numpy(dsp.windows(spec)[:, None])
        py.append((float(torch.sigmoid(model(w)).mean()), dsp.quality_index(x)))
        items.append({"file": r["file"], "pcm16": base64.b64encode(raw.astype(np.int16).tobytes()).decode()})
        if safety:
            cam, emb, _ = cam_and_embedding(model, spec)
            ck = gate.signal_checks(x)
            d = emb - np.array(safety["ood"]["mean"])
            ood = float(np.sqrt(d @ np.array(safety["ood"]["precision"]) @ d))
            seg = {k: np.array(v) for k, v in safety["seg"].items()}
            pyx.append({"checks": ck, "ood": ood, "path": segment.decode(spec, seg).tolist(), "cam_sum": float(cam.sum()),
                        "cam_max": float(cam.max())})

js = r"""
const H = require(process.argv[2]); const fs = require('fs');
const model = H.loadModel(JSON.parse(fs.readFileSync(process.argv[3])));
const items = JSON.parse(fs.readFileSync(process.argv[4]));
const safety = fs.existsSync(process.argv[6]) ? JSON.parse(fs.readFileSync(process.argv[6])) : null;
const extra = [];
const out = items.map(it => {
  const b = Buffer.from(it.pcm16, 'base64'); const i16 = new Int16Array(b.buffer, b.byteOffset, b.length / 2);
  const x = Float64Array.from(i16, v => v / 32768); const a = H.analyse(model, x, safety);
  if (safety) { let cs = 0, cm = 0; for (const v of a.cam) { cs += v; cm = Math.max(cm, v); }
    extra.push({checks: a.checks, ood: a.oodDist, path: Array.from(a.path), cam_sum: cs, cam_max: cm}); }
  return [a.score, a.quality];
});
const ex = JSON.parse(fs.readFileSync(process.argv[5]));
const exOut = ex.map(e => e.sites.map(s => {
  const b = Buffer.from(s.pcm16, 'base64'); const i16 = new Int16Array(b.buffer, b.byteOffset, b.length / 2);
  const a = H.analyse(model, Float64Array.from(i16, v => v / 32768)); return [a.score, a.quality, s.py_score, s.py_quality];
}));
console.log(JSON.stringify({out, exOut, extra}));
"""
with tempfile.TemporaryDirectory() as d:
    open(f"{d}/run.js", "w").write(js)
    json.dump(items, open(f"{d}/items.json", "w"))
    res = subprocess.run(["node", f"{d}/run.js", str(ROOT / "docs" / "hridoy_core.js"), str(ROOT / "docs" / "model.json"),
                          f"{d}/items.json", str(ROOT / "docs" / "examples.json"), str(safety_path)],
                         capture_output=True, text=True, check=True)
parsed = json.loads(res.stdout)
js_out = np.array(parsed["out"])
ex_pairs = np.array([row for child in parsed["exOut"] for row in child])
py_out = np.array(py)
d_score = np.abs(js_out[:, 0] - py_out[:, 0])
d_q = np.abs(js_out[:, 1] - py_out[:, 1])
rule = json.load(open(ROOT / "results" / "decision_rule.json"))
flip = int(((js_out[:, 0] >= rule["tau_cnn"]) != (py_out[:, 0] >= rule["tau_cnn"])).sum())
report = {"recordings": len(items), "max_abs_score_diff": float(d_score.max()), "mean_abs_score_diff": float(d_score.mean()),
          "max_abs_quality_diff": float(d_q.max()), "threshold_flips": flip}

report["demo_sites_checked"] = int(len(ex_pairs))
if safety:
    jx = parsed["extra"]
    report["safety_layer"] = {
        "max_abs_diff_snr_db": max(abs(a["checks"]["snr_db"] - b["checks"]["snr_db"]) for a, b in zip(pyx, jx)),
        "max_abs_diff_band_ratio": max(abs(a["checks"]["band_ratio"] - b["checks"]["band_ratio"]) for a, b in zip(pyx, jx)),
        "max_abs_diff_clip_rate": max(abs(a["checks"]["clip_rate"] - b["checks"]["clip_rate"]) for a, b in zip(pyx, jx)),
        "max_rel_diff_ood_distance": max(abs(a["ood"] - b["ood"]) / a["ood"] for a, b in zip(pyx, jx)),
        "max_rel_diff_cam_sum": max(abs(a["cam_sum"] - b["cam_sum"]) / max(a["cam_sum"], 1e-9) for a, b in zip(pyx, jx)),
        "segmentation_frames_agreeing": float(np.mean([np.mean(np.array(a["path"]) == np.array(b["path"])) for a, b in zip(pyx, jx)]))}
report["demo_max_abs_score_diff_vs_stored"] = float(np.abs(ex_pairs[:, 0] - ex_pairs[:, 2]).max())
for path in [ROOT / "results" / "parity_check.json", ROOT / "docs" / "parity.json"]:
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)
print(json.dumps(report, indent=2))
assert d_score.max() < 1e-3 and d_q.max() < 1e-6 and flip == 0, "browser and Python disagree"
assert report["demo_max_abs_score_diff_vs_stored"] < 1e-3, "demo examples disagree"
if safety:
    sl = report["safety_layer"]
    assert sl["max_abs_diff_snr_db"] < 1e-6 and sl["max_rel_diff_ood_distance"] < 1e-3 and sl["segmentation_frames_agreeing"] > 0.999, sl
print("PASS: browser code matches Python")
