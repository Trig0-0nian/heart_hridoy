"""Pre-model signal checks. They run before the CNN, so a bad recording is sent back with a reason
instead of being scored. Every check is mirrored in docs/hridoy_core.js (scripts/06_parity_check.py)."""
import numpy as np
from scipy import signal

from . import config as C

BAND = (25, 400)                       # where S1, S2 and most murmur energy sit
SOS = signal.butter(4, BAND, btype="bandpass", fs=C.SR, output="sos")   # 4th-order Butterworth, as 4 biquads


def bandpass(x):
    """Causal Butterworth band-pass (scipy.signal.sosfilt). Causal so the browser can repeat it exactly."""
    return signal.sosfilt(SOS, x)


def percentile(a, q):
    """numpy's default (linear) percentile, written out so the JavaScript copy matches."""
    s = np.sort(a)
    pos = q / 100 * (len(s) - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def signal_checks(x):
    """Three numbers per recording:
    clip_rate   share of samples within 1% of the recording's peak (flat tops from a saturated microphone)
    band_ratio  share of the energy that falls in the 25-400 Hz heart band (low = mostly hiss, voices or rubbing)
    snr_db      loud frames (95th percentile) over quiet frames (20th percentile) of heart-band energy, in dB;
                a clear heartbeat has loud beats over a quiet floor, steady noise does not
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    peak = float(np.max(np.abs(x))) + 1e-12
    clip_rate = float(np.mean(np.abs(x) >= 0.99 * peak))
    y = bandpass(x)
    band_ratio = float(np.sum(y ** 2) / (np.sum(x ** 2) + 1e-20))
    n = len(y) // C.HOP
    e = (y[: n * C.HOP].reshape(n, C.HOP) ** 2).mean(axis=1) + 1e-20
    snr_db = float(10 * np.log10(percentile(e, 95) / percentile(e, 20)))
    return {"clip_rate": clip_rate, "band_ratio": band_ratio, "snr_db": snr_db}


def site_status(checks, quality, th):
    """Usable or not, with the reason a health worker can act on. `th` comes from training recordings."""
    if checks["clip_rate"] > th["clip_max"]:
        return False, "clipped"
    if checks["snr_db"] < th["snr_min"]:
        return False, "too_noisy"
    if checks["band_ratio"] < th["band_min"]:
        return False, "weak_heart_sound"
    if quality < th["quality_min"]:
        return False, "no_steady_beat"
    return True, "ok"
