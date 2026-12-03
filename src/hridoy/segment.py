"""Heart-cycle segmentation: label every 20 ms frame as S1, systole, S2 or diastole.
A softmax classifier on 7 neighbouring spectrogram frames gives per-frame probabilities, then a cyclic
hidden Markov model (S1 -> systole -> S2 -> diastole -> S1) finds the most likely state sequence with
Viterbi decoding, in the spirit of Springer et al. (2016). Trained and tested on the CirCor annotations."""
import numpy as np

from . import config as C

STATES = ["S1", "systole", "S2", "diastole"]
CONTEXT = 3                                   # frames each side


def frame_features(spec):
    """(frames, bins * (2*CONTEXT+1)) with edge padding."""
    s = spec.T
    pad = np.pad(s, ((CONTEXT, CONTEXT), (0, 0)), mode="edge")
    return np.concatenate([pad[i:i + len(s)] for i in range(2 * CONTEXT + 1)], axis=1).astype(np.float32)


def labels_from_tsv(tsv_path, n_frames):
    """Frame labels 0..3 for S1/systole/S2/diastole, -1 where not annotated. Frame centre = (i*HOP + N_FFT/2)/SR."""
    t = (np.arange(n_frames) * C.HOP + C.N_FFT / 2) / C.SR
    lab = np.full(n_frames, -1)
    for line in open(tsv_path):
        a, b, st = line.split()
        st = int(st)
        if st in (1, 2, 3, 4):
            lab[(t >= float(a)) & (t < float(b))] = st - 1
    return lab


def viterbi(logp, log_stay, log_move):
    """Cyclic left-to-right HMM. logp: (frames, 4) log emission scores."""
    n = len(logp)
    d = logp[0].copy()
    back = np.zeros((n, 4), dtype=np.int8)
    for t in range(1, n):
        stay = d + log_stay
        move = np.roll(d + log_move, 1)            # from state k-1 into state k
        back[t] = np.where(stay >= move, 0, 1)
        d = np.maximum(stay, move) + logp[t]
    path = np.zeros(n, dtype=np.int8)
    path[-1] = int(np.argmax(d))
    for t in range(n - 1, 0, -1):
        path[t - 1] = path[t] if back[t, path[t]] == 0 else (path[t] - 1) % 4
    return path


def decode(spec, model):
    """model: dict with W (features x 4), b (4), log_prior (4), log_stay (4), log_move (4)."""
    z = frame_features(spec) @ model["W"] + model["b"]
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True)) - model["log_prior"]   # hybrid HMM: posterior / prior
    return viterbi(logp, model["log_stay"], model["log_move"])


def heart_rate(path):
    """Beats per minute from S1 onsets (median interval)."""
    on = np.where((path == 0) & (np.roll(path, 1) == 3))[0]
    if len(on) < 3:
        return None
    iv = np.diff(on) * C.HOP / C.SR
    return float(60 / np.median(iv))
