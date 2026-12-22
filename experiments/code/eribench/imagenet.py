"""ImageNet-scale evaluation: torchvision pretrained models on ImageNetV2
(matched-frequency; Recht et al., 2019), which the models were not trained on.
Images: resize 256, center crop 224, pixels in [0,1]; normalization is part of
the model so perturbations and attributions live in pixel space."""
import os
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
import torchvision.transforms.functional as TF

ROOT = os.path.expanduser(os.environ.get("ERI_DATA", "~/eri-data"))
V2 = os.path.join(ROOT, "imagenetv2", "imagenetv2-matched-frequency-format-val")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

MODELS = {
    "resnet50": ("resnet50", "IMAGENET1K_V2"),
    "densenet121": ("densenet121", "IMAGENET1K_V1"),
    "convnext_tiny": ("convnext_tiny", "IMAGENET1K_V1"),
    "swin_t": ("swin_t", "IMAGENET1K_V1"),
    "vit_b_16": ("vit_b_16", "IMAGENET1K_V1"),   # ~30x slower on Apple MPS; run at reduced size
}


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("m", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.m) / self.s


def load_model(name, device):
    fn, w = MODELS[name]
    net = getattr(torchvision.models, fn)(weights=w)
    for mod in net.modules():                      # gradients through ReLU must not be in-place
        if isinstance(mod, nn.ReLU): mod.inplace = False
    return nn.Sequential(Normalize(), net).to(device).eval()


def _files():
    out = []
    for c in range(1000):
        d = os.path.join(V2, str(c))
        out += [(os.path.join(d, f), c) for f in sorted(os.listdir(d))]
    return out


def _load(path):
    im = Image.open(path).convert("RGB")
    im = TF.center_crop(TF.resize(im, 256), 224)
    return TF.to_tensor(im)


def load_images(n, device, seed=0, n_bg=16):
    """Fixed random subset of n ImageNetV2 images (indices into the sorted file
    list), plus n_bg disjoint images used as GradientSHAP baselines."""
    files = _files()
    perm = np.random.RandomState(1000 + seed).permutation(len(files))
    ids, bg_ids = perm[:n], perm[n:n + n_bg]
    X = torch.stack([_load(files[i][0]) for i in ids]).to(device)
    bg = torch.stack([_load(files[i][0]) for i in bg_ids]).to(device)
    return X, ids, bg


def labels(ids):
    files = _files()
    return np.array([files[i][1] for i in ids])
