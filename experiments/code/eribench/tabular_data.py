"""Tabular / time-series datasets for ERI-Bench-v2. All features are
standardized with training-split statistics. Every loader returns a dict:

  x_train, y_train, x_val, y_val, x_test, y_test   (float32 / int64 numpy)
  temporal_pairs : (P, 2) int array of test-row index pairs (t, t+1) that are
                   consecutive in time within the same recording/subject and
                   have the same true label (None if the dataset has no time order)
  redundancy_pairs : list of (i, j) feature pairs used for ERI-R
  support : list of ground-truth relevant feature indices (synthetic only)
  feature_names, name
"""
import os
import numpy as np

DATA = os.path.expanduser(os.environ.get("ERI_DATA", "~/eri-data"))


def _standardize(tr, *others):
    mu, sd = tr.mean(0), tr.std(0) + 1e-8
    return [(a - mu) / sd for a in (tr,) + others]


def _corr_pairs(x, k, min_abs=0.8, max_abs=0.98):
    """Up to k disjoint feature pairs with the largest |correlation| in [min_abs, max_abs)
    (exact duplicates are excluded: they would make ERI-R trivially 1)."""
    c = np.corrcoef(x, rowvar=False)
    np.fill_diagonal(c, 0)
    iu = np.triu_indices_from(c, 1)
    order = np.argsort(-np.abs(c[iu]))
    used, pairs = set(), []
    for o in order:
        i, j = int(iu[0][o]), int(iu[1][o])
        if abs(c[i, j]) < min_abs or len(pairs) >= k:
            break
        if abs(c[i, j]) >= max_abs or i in used or j in used:
            continue
        pairs.append((i, j, float(np.sign(c[i, j])))); used |= {i, j}
    return pairs


def load_har():
    root = os.path.join(DATA, "har", "UCI HAR Dataset")
    rd = lambda p: np.loadtxt(os.path.join(root, p))
    xtr, ytr, str_ = rd("train/X_train.txt"), rd("train/y_train.txt").astype(int) - 1, rd("train/subject_train.txt").astype(int)
    xte, yte, ste = rd("test/X_test.txt"), rd("test/y_test.txt").astype(int) - 1, rd("test/subject_test.txt").astype(int)
    subs = np.unique(str_)
    val_subs = np.random.RandomState(0).choice(subs, 5, replace=False)   # subject-wise validation
    vm = np.isin(str_, val_subs)
    xtr_, xva = xtr[~vm], xtr[vm]
    xtr_, xva, xte = _standardize(xtr_, xva, xte)
    # test rows are stored in time order within each subject (50% overlapping windows)
    t = np.arange(len(yte) - 1)
    keep = (ste[t] == ste[t + 1]) & (yte[t] == yte[t + 1])
    names = [l.split()[1] for l in open(os.path.join(root, "features.txt"))]
    return dict(name="HAR", x_train=xtr_.astype(np.float32), y_train=ytr[~vm], x_val=xva.astype(np.float32),
                y_val=ytr[vm], x_test=xte.astype(np.float32), y_test=yte,
                temporal_pairs=np.stack([t[keep], t[keep] + 1], 1),
                redundancy_pairs=_corr_pairs(xtr_, 5, 0.8), support=None, feature_names=names)


def load_eeg_eye():
    path = os.path.join(DATA, "eeg_eye", "eeg_eye_state.arff")
    lines = open(path).read().split("@DATA")[1].strip().splitlines()
    arr = np.array([[float(v) for v in l.split(",")] for l in lines if l.strip()])
    x, y = arr[:, :14], arr[:, 14].astype(int)
    idx = np.arange(len(y))
    # drop the known recording spikes: robust z > 6 on any channel
    med = np.median(x, 0); mad = np.median(np.abs(x - med), 0) * 1.4826 + 1e-8
    ok = (np.abs((x - med) / mad) < 6).all(1)
    x, y, idx = x[ok], y[ok], idx[ok]
    # contiguous-block split: 150 blocks (~0.75 s each) assigned 60/15/25 % to
    # train/val/test. Coarser blocks (20) made test drift dominate (acc < majority).
    nb = 150
    blocks = np.array_split(np.arange(len(y)), nb)
    perm = np.random.RandomState(0).permutation(nb)
    sel = lambda ids: np.concatenate([blocks[b] for b in sorted(ids)])
    tr, va, te = sel(perm[:90]), sel(perm[90:112]), sel(perm[112:])
    xtr, xva, xte = _standardize(x[tr], x[va], x[te])
    oi, yte = idx[te], y[te]
    t = np.arange(len(te) - 1)
    keep = (oi[t + 1] - oi[t] == 1) & (yte[t] == yte[t + 1])
    names = "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()
    return dict(name="EEG-EyeState", x_train=xtr.astype(np.float32), y_train=y[tr], x_val=xva.astype(np.float32),
                y_val=y[va], x_test=xte.astype(np.float32), y_test=yte,
                temporal_pairs=np.stack([t[keep], t[keep] + 1], 1),
                redundancy_pairs=_corr_pairs(xtr, 3, 0.8), support=None, feature_names=names)


def load_synthetic(rho=0.9, n=10000, seed=0):
    """Known-support benchmark. u ~ N(0, I_10); y = 1[u0 + u1 - u2 + 0.5 u3 > 0].
    Feature 10 is a noisy copy of feature 0 (corr rho). True support = {0,1,2,3}
    (feature 10 is in the same redundancy group as 0)."""
    r = np.random.RandomState(1000 + seed)
    u = r.randn(n, 10)
    y = (u[:, 0] + u[:, 1] - u[:, 2] + 0.5 * u[:, 3] > 0).astype(int)
    red = rho * u[:, :1] + np.sqrt(1 - rho ** 2) * r.randn(n, 1)
    x = np.concatenate([u, red], 1)
    tr, va, te = slice(0, 6000), slice(6000, 8000), slice(8000, n)
    xtr, xva, xte = _standardize(x[tr], x[va], x[te])
    return dict(name="Synthetic", x_train=xtr.astype(np.float32), y_train=y[tr], x_val=xva.astype(np.float32),
                y_val=y[va], x_test=xte.astype(np.float32), y_test=y[te], temporal_pairs=None,
                redundancy_pairs=[(0, 10, 1.0)], support=[0, 1, 2, 3, 10],
                feature_names=[f"u{i}" for i in range(10)] + ["u0_copy"])


LOADERS = {"har": load_har, "eeg": load_eeg_eye, "synth": load_synthetic}
