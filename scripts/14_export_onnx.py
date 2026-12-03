"""Step 10: export the CNN to ONNX (models/hridoy_cnn.onnx) for fast CPU inference anywhere
(onnxruntime in Python, onnxruntime-web, phones), and check it matches PyTorch on held-out windows.
The demo itself uses the dependency-free JavaScript port in docs/hridoy_core.js.

    python scripts/14_export_onnx.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp  # noqa: E402
from hridoy.model import MurmurCNN  # noqa: E402

import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402

model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
model.eval()


class WithSigmoid(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.sigmoid(self.m(x))


path = ROOT / "models" / "hridoy_cnn.onnx"
dummy = torch.zeros(1, 1, C.N_BINS, C.WIN_FRAMES)
wrapped = WithSigmoid(model).eval()
torch.onnx.export(wrapped, dummy, str(path), input_names=["spectrogram_window"], output_names=["murmur_probability"],
                  dynamic_axes={"spectrogram_window": {0: "batch"}, "murmur_probability": {0: "batch"}}, opset_version=17,
                  dynamo=False)

rec = pd.read_csv(ROOT / "cache" / "recordings.csv")
files = rec[rec.split == "test"].sample(40, random_state=C.SEED).file
wins = np.concatenate([dsp.windows(dsp.log_spectrogram(dsp.load_wav(os.path.join(C.DATA_DIR, f)))) for f in files])[:, None]
with torch.no_grad():
    t0 = time.time(); ref = torch.sigmoid(model(torch.from_numpy(wins))).numpy(); t_torch = time.time() - t0
sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
t0 = time.time(); got = sess.run(None, {"spectrogram_window": wins.astype(np.float32)})[0]; t_ort = time.time() - t0
report = {"file": "models/hridoy_cnn.onnx", "size_kb": round(path.stat().st_size / 1024, 1), "windows_checked": int(len(wins)),
          "max_abs_diff_vs_pytorch": float(np.abs(got - ref).max()), "ms_per_window_onnxruntime_cpu": 1000 * t_ort / len(wins),
          "ms_per_window_pytorch_cpu": 1000 * t_torch / len(wins), "opset": 17}
with open(ROOT / "results" / "onnx_check.json", "w") as fh:
    json.dump(report, fh, indent=2)
print(json.dumps(report, indent=2))
assert report["max_abs_diff_vs_pytorch"] < 1e-4
