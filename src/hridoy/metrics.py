"""Metrics in clinical units, the PhysioNet 2022 cost, and bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import roc_auc_score

from . import config as C


def threshold_for_sensitivity(scores, y, target=C.TARGET_SENSITIVITY):
    """Highest threshold that still catches at least `target` of the murmurs (so specificity is as high
    as possible at that sensitivity). Chosen on cross-validation predictions only."""
    pos = np.sort(scores[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))          # need at least k positives at or above the threshold
    return float(pos[k - 1])


def sens_spec(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def weighted_accuracy(pred3, true3):
    """PhysioNet 2022 murmur score. Classes 'Present', 'Unknown', 'Absent'; weights 5, 3, 1."""
    w = {"Present": 5, "Unknown": 3, "Absent": 1}
    num = sum(w[t] for p, t in zip(pred3, true3) if p == t)
    den = sum(w[t] for t in true3)
    return num / den


def outcome_cost(referred, abnormal):
    """Mean cost per child under the PhysioNet 2022 cost model.
    referred: bool array (sent for expert screening); abnormal: bool array (cardiologist outcome)."""
    referred = np.asarray(referred, bool); abnormal = np.asarray(abnormal, bool)
    n = len(referred)
    tp = (referred & abnormal).sum(); fn = (~referred & abnormal).sum()
    total = C.COST_ALGORITHM * n + C.expert_cost(referred.sum(), n) + C.COST_TREATMENT * tp + C.COST_ERROR * fn
    return float(total / n)


def bootstrap(fn, n, reps=C.BOOTSTRAP_REPS, seed=C.SEED):
    """95% percentile interval of fn(idx) over child-level resamples."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        v = fn(rng.integers(0, n, n))
        if v is not None and np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def auroc(scores, y):
    return float(roc_auc_score(y, scores)) if len(set(y)) == 2 else float("nan")
