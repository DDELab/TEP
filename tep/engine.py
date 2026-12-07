import numpy as np
import torch
from tep.data import autocast


@torch.no_grad()
def predict(model, loader, device):
    """Score every bag from a loader of (x, mask, y, idx).

    Returns arrays aligned with each other: scores, labels, bag sizes, dataset index."""
    model.eval()
    scores, labels, sizes, idxs = [], [], [], []
    for x, mask, y, idx in loader:
        x, mask = x.to(device), mask.to(device)
        with autocast(device):
            s = model.score(x, mask)
        scores.append(s.float().cpu().numpy())
        labels.append(y.numpy())
        sizes.append((~mask).sum(1).cpu().numpy())
        idxs.append(idx.numpy())
    if not scores:
        raise ValueError("no bags to score")
    return tuple(np.concatenate(a) for a in (scores, labels, sizes, idxs))
