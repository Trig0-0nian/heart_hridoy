"""Where the CNN listens. The network ends in global average pooling and one linear layer, so the class
activation map (CAM, Zhou et al. 2016) is exact: sum over channels of (head weight x last-layer activation).
For this architecture Grad-CAM gives the same map up to a constant, with no gradients needed, which is why
the browser can draw it live. Also returns the pooled 64-number embedding used by the OOD check."""
import numpy as np
import torch

from . import config as C
from .dsp import windows


@torch.no_grad()
def cam_and_embedding(model, spec):
    """spec: (bins, frames). Returns (cam: bins x frames, positive part averaged over windows;
    embedding: 64 numbers averaged over windows; window probabilities)."""
    model.eval()
    w = windows(spec)
    x = torch.from_numpy(w[:, None])
    a = model.features(x)                                  # (n, 64, 6, 24)
    emb = a.mean(dim=(2, 3))                               # (n, 64)
    probs = torch.sigmoid(model.head(emb)).squeeze(1).numpy()
    wk = model.head.weight[0]                              # (64,)
    cam = torch.einsum("c,ncij->nij", wk, a).clamp(min=0).numpy()   # (n, 6, 24)
    n_frames = max(spec.shape[1], C.WIN_FRAMES)
    acc = np.zeros((C.N_BINS, n_frames)); cnt = np.zeros(n_frames)
    starts = range(0, spec.shape[1] - C.WIN_FRAMES + 1, C.WIN_HOP_FRAMES) if spec.shape[1] >= C.WIN_FRAMES else [0]
    fb, ft = C.N_BINS // cam.shape[1], 8                   # each CAM cell covers 8 bins x 8 frames
    for k, s in enumerate(starts):
        up = np.kron(cam[k], np.ones((fb, ft)))           # (48, 192)
        acc[:, s:s + up.shape[1]] += up
        cnt[s:s + up.shape[1]] += 1
    acc = acc[:, : spec.shape[1]] / np.maximum(cnt[: spec.shape[1]], 1)
    return acc, emb.mean(dim=0).numpy(), probs
