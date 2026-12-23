"""Decision thresholds and the lungs-hidden mask (numpy only)."""

import numpy as np


def rates(y, p, t):
    pred = p >= t
    sens = float((pred & (y == 1)).sum() / max((y == 1).sum(), 1))
    spec = float((~pred & (y == 0)).sum() / max((y == 0).sum(), 1))
    return {"threshold": round(float(t), 4), "sensitivity": round(sens, 4), "specificity": round(spec, 4),
            "accuracy": round(float((pred == (y == 1)).mean()), 4),
            "missed_pneumonia": int((~pred & (y == 1)).sum()), "false_alarms": int((pred & (y == 0)).sum())}


def threshold_for_sensitivity(y, p, target=0.95):
    """Highest threshold whose sensitivity on (validation) data is still >= target."""
    for t in sorted(np.unique(p), reverse=True):
        if ((p >= t) & (y == 1)).sum() / (y == 1).sum() >= target:
            return float(t)
    return 0.0


def hide_lungs(x, keep=0.15):
    x = x.copy()
    n = x.shape[1]
    b = int(n * keep)
    x[:, b:n - b, b:n - b] = 0
    return x
