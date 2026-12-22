"""CIFAR-10 loading, fixed train/val split, GPU-side augmentation.

Inputs are kept in [0,1] pixel space; normalization is part of the model,
so every perturbation and shift is defined on real pixel values.
"""
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

DATA_ROOT = os.path.expanduser(os.environ.get("ERI_DATA", "~/eri-data"))
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
VAL_SIZE = 5000
SPLIT_SEED = 12345


def _to_tensor(ds):
    x = torch.tensor(ds.data).permute(0, 3, 1, 2).float().div_(255.0)
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x, y


def load_cifar10(device, split_manifest_path=None):
    """Returns dict with train/val/test tensors on `device` (pixels in [0,1]).

    The 50k training set is split once into 45k train / 5k validation with a
    fixed seed. Validation is used for all model/checkpoint/explainer
    selection; test is used only for final reporting.
    """
    tr = torchvision.datasets.CIFAR10(DATA_ROOT, train=True, download=True)
    te = torchvision.datasets.CIFAR10(DATA_ROOT, train=False, download=True)
    xtr, ytr = _to_tensor(tr)
    xte, yte = _to_tensor(te)
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(ytr))
    val_idx, train_idx = perm[:VAL_SIZE], perm[VAL_SIZE:]
    if split_manifest_path is not None and not os.path.exists(split_manifest_path):
        with open(split_manifest_path, "w") as f:
            json.dump({"split_seed": SPLIT_SEED, "val_size": VAL_SIZE,
                       "val_idx_first10": val_idx[:10].tolist(),
                       "train_n": int(len(train_idx)), "val_n": int(len(val_idx)),
                       "test_n": int(len(yte))}, f, indent=2)
    t = lambda a: torch.as_tensor(a)
    return {
        "x_train": xtr[t(train_idx)].to(device), "y_train": ytr[t(train_idx)].to(device),
        "x_val": xtr[t(val_idx)].to(device), "y_val": ytr[t(val_idx)].to(device),
        "x_test": xte.to(device), "y_test": yte.to(device),
    }


def augment(x):
    """Per-sample random crop (reflect pad 4) + horizontal flip, on device."""
    n = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), device=x.device)
    j = torch.randint(0, 9, (n,), device=x.device)
    ar = torch.arange(32, device=x.device)
    # gather rows, then columns
    xr =torch.gather(xp, 2, (i[:, None] + ar)[:, None, :, None].expand(n, 3, 32, 40))
    xc = torch.gather(xr, 3, (j[:, None] + ar)[:, None, None, :].expand(n, 3, 32, 32))
    flip = torch.rand(n, device=x.device) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), xc.flip(3), xc)
