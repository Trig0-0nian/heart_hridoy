"""Signal processing. I keep it to plain numpy so the browser demo (docs/index.html) can repeat
every step exactly; tests/test_parity.py checks that both give the same numbers."""
import numpy as np
from scipy.io import wavfile

from . import config as C

HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(C.N_FFT) / C.N_FFT)   # periodic Hann window


def load_wav(path):
    """Read a 16-bit WAV as float in [-1, 1]. CirCor files are mono, 4 kHz."""
    sr, x = wavfile.read(path)
    if sr != C.SR:
        raise ValueError(f"{path}: expected {C.SR} Hz, got {sr} Hz")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype == np.int16:
        x = x.astype(np.float64) / 32768.0
    return x.astype(np.float64)


def power_frames(x):
    """Short-time power spectrum. Returns (n_frames, N_FFT//2 + 1)."""
    x = x - x.mean()
    n_frames = 1 + (len(x) - C.N_FFT) // C.HOP if len(x) >= C.N_FFT else 0
    if n_frames <= 0:
        x = np.pad(x, (0, C.N_FFT - len(x)))
        n_frames = 1
    idx = np.arange(C.N_FFT)[None, :] + C.HOP * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(x[idx] * HANN, axis=1)
    return spec.real ** 2 + spec.imag ** 2


def log_spectrogram(x):
    """Log power in the heart band (31-766 Hz), standardised per recording so that
    stethoscope gain and loudness do not matter. Returns (N_BINS, n_frames) float32."""
    p = power_frames(x)
    s = np.log10(p[:, C.F_LO_BIN:C.F_HI_BIN] + C.LOG_EPS).T
    s = (s - s.mean()) / (s.std() + 1e-6)
    return s.astype(np.float32)


def quality_index(x):
    """0..1. How strongly the low-band energy repeats at a heart-rate period.
    A clean recording has a clear beat; talking, rubbing and crying do not."""
    p = power_frames(x)
    e = np.log10(p[:, C.QI_BAND[0]:C.QI_BAND[1]].sum(axis=1) + C.LOG_EPS)
    e = e - e.mean()
    denom = float(np.dot(e, e))
    if denom <= 0 or len(e) <= C.QI_MAX_LAG + 1:
        return 0.0
    best = 0.0
    for k in range(C.QI_MIN_LAG, C.QI_MAX_LAG + 1):
        r = float(np.dot(e[:-k], e[k:])) / denom
        best = max(best, r)
    return best


def windows(spec):
    """Cut a (bins, frames) spectrogram into overlapping 4 s windows. Short recordings are zero-padded."""
    n = spec.shape[1]
    if n < C.WIN_FRAMES:
        out = np.zeros((C.N_BINS, C.WIN_FRAMES), dtype=np.float32)
        out[:, :n] = spec
        return out[None]
    starts = range(0, n - C.WIN_FRAMES + 1, C.WIN_HOP_FRAMES)
    return np.stack([spec[:, s:s + C.WIN_FRAMES] for s in starts])
