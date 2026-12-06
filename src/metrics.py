"""Step 2: calibration metrics.

ECE (Expected Calibration Error): split predictions into bins by confidence,
compare average confidence vs actual accuracy in each bin, weight by bin size.
Lower = better calibrated.
"""
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


def ece_score(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = ids == b
        if mask.sum() == 0:
            continue
        gap = abs(y_true[mask].mean() - y_prob[mask].mean())
        ece += mask.mean() * gap
    return ece


def summarize(y_true, y_prob):
    return {
        "ECE": ece_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob),
        "LogLoss": log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6)),
    }
