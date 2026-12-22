"""Planted-feature CIFAR-10: a class-coded 8x8 patch at a random position.

Each class c has a fixed random binary 8x8x3 pattern. For every image the label
is the patch class; the patch class equals the CIFAR class with probability 0.5
and is uniform otherwise, so the object is only weakly predictive and the model
must use the patch. The ground-truth evidence for each image is the patch mask.
"""
import numpy as np
import torch

PATCH = 8


def patterns(seed=4242):
    r = np.random.RandomState(seed)
    return torch.tensor(r.randint(0, 2, size=(10, 3, PATCH, PATCH)), dtype=torch.float32)


def plant(x, y_obj, seed, p_match=0.5):
    """x: (N,3,32,32) in [0,1] on any device; returns patched x, label, mask (N,1,32,32)."""
    r = np.random.RandomState(seed)
    n = x.shape[0]
    match = r.rand(n) < p_match
    lab = np.where(match, y_obj.cpu().numpy(), r.randint(0, 10, n))
    pos = r.randint(0, 32 - PATCH + 1, size=(n, 2))
    pat = patterns().to(x.device)
    xp = x.clone(); mask = torch.zeros(n, 1, 32, 32, device=x.device)
    for i in range(n):
        a, b = pos[i]
        xp[i, :, a:a + PATCH, b:b + PATCH] = pat[lab[i]]
        mask[i, :, a:a + PATCH, b:b + PATCH] = 1
    return xp, torch.as_tensor(lab, device=x.device), mask
