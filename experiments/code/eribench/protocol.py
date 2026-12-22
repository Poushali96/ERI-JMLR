"""The single declared ERI protocol used for every number in ERI-Bench-v2.

Explanation dissimilarity
    d(g, g') = || g/||g||_2  -  g'/||g'||_2 ||_2      in [0, 2]
    (a zero map is left as the zero vector, so d(0, g') = 1 and d(0, 0) = 0).
    Hence 0 <= Delta <= 2 and ERI = 1/(1+Delta) in [1/3, 1].
    A random control gives Delta ~ sqrt(2) (ERI ~ 0.414); a constant map gives
    Delta = 0 (ERI = 1), which shows that invariance alone is uninformative.

Admissibility (classification)
    same predicted class, |p_max(x) - p_max(x')| <= 0.15  (confidence of the
    clean predicted class), and JS(softmax(x), softmax(x')) <= 0.03 (nats).

Comparators (Yeh et al., 2019), computed on exactly the same samples
    avg-sensitivity = mean_m ||g - g'_m||_2          (raw maps, all pairs)
    max-sensitivity = max_m  ||g - g'_m||_2          (raw maps, all pairs)
"""
import torch

CONF_TOL = 0.15
JS_TOL = 0.03
EPS = 1e-12


def unit(g):
    g = g.flatten(1)
    n = g.norm(dim=1, keepdim=True)
    return torch.where(n > EPS, g / n.clamp_min(EPS), torch.zeros_like(g))


def eri_distance(g, h):
    """d in [0,2] between L2-normalized maps; per-row."""
    return (unit(g) - unit(h)).norm(dim=1)


def raw_distance(g, h):
    return (g.flatten(1) - h.flatten(1)).norm(dim=1)


def topk_overlap(g, h, frac=0.1):
    """Jaccard overlap of the top-`frac` pixels by channel-summed |attribution|."""
    a = g.abs().sum(1).flatten(1) if g.dim() == 4 else g.abs().flatten(1)
    b = h.abs().sum(1).flatten(1) if h.dim() == 4 else h.abs().flatten(1)
    k = max(1, int(frac * a.shape[1]))
    ia = torch.zeros_like(a, dtype=torch.bool).scatter_(1, a.topk(k, 1).indices, True)
    ib = torch.zeros_like(b, dtype=torch.bool).scatter_(1, b.topk(k, 1).indices, True)
    return (ia & ib).sum(1).float() / (ia | ib).sum(1).float()


def js_div(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * (a.clamp_min(EPS).log() - b.clamp_min(EPS).log())).sum(1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def admissible(p, q, target):
    """p, q: softmax rows for clean/transformed (or old/new model); target: clean class."""
    same = q.argmax(1) == target
    conf = (p.gather(1, target[:, None]) - q.gather(1, target[:, None])).abs().squeeze(1)
    js = js_div(p, q)
    return same & (conf <= CONF_TOL) & (js <= JS_TOL), conf, js


def eri(delta):
    return 1.0 / (1.0 + delta)
