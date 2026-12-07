"""Detection metrics. Convention everywhere: label 1 = stego, higher score = more likely stego."""
import numpy as np
from sklearn.metrics import roc_curve, auc


def wauc(y_true, score):
    """Weighted AUC (ALASKA): TPR in [0, 0.4] weighted 2x, [0.4, 1] weighted 1x."""
    fpr, tpr, _ = roc_curve(y_true, score, pos_label=1, drop_intermediate=False)
    bounds, weights = [0.0, 0.4, 1.0], [2, 1]
    norm = np.dot(np.diff(bounds), weights)
    total = 0.0
    for i, w in enumerate(weights):
        lo, hi = bounds[i], bounds[i + 1]
        m = (lo < tpr) & (tpr < hi)
        if m.sum() == 0:
            continue
        pad = np.linspace(fpr[m][-1], 1, 100)
        x = np.concatenate([fpr[m], pad])
        y = np.concatenate([tpr[m], [hi] * len(pad)]) - lo
        total += auc(x, y) * w
    return total / norm


def pe(y_true, score):
    """Minimum average error under equal priors."""
    fpr, tpr, _ = roc_curve(y_true, score, pos_label=1, drop_intermediate=False)
    return float(np.min(0.5 * (fpr + 1 - tpr)))


def md5(y_true, score):
    """Missed detection rate at 5% false alarms."""
    fpr, tpr, _ = roc_curve(y_true, score, pos_label=1, drop_intermediate=False)
    return float(1 - np.interp(0.05, fpr, tpr))
