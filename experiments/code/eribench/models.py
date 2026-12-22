import torch
import torch.nn as nn
import torchvision

from .cifar_data import MEAN, STD


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def resnet18_cifar(num_classes=10):
    """CIFAR-adapted ResNet-18 (3x3 stem, no max-pool) with input normalization
    inside the model, so attributions are taken w.r.t. [0,1] pixels.
    ReLUs are made non-inplace so DeepLIFT hooks work."""
    m = torchvision.models.resnet18(num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    for mod in m.modules():
        if isinstance(mod, nn.ReLU):
            mod.inplace = False
    return nn.Sequential(Normalize(MEAN, STD), m)


class _SafeBlock(nn.Module):
    """BasicBlock with separate ReLU modules and no in-place add (for DeepLIFT).
    Parameter-free wrapper: state_dict keys are unchanged."""
    def __init__(self, blk):
        super().__init__()
        self.conv1, self.bn1, self.conv2, self.bn2 = blk.conv1, blk.bn1, blk.conv2, blk.bn2
        self.downsample = blk.downsample
        self.relu1, self.relu2 = nn.ReLU(), nn.ReLU()

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu2(out + idt)


def load_for_attribution(path, device):
    """Load a trained checkpoint into an eval-mode, DeepLIFT-safe model."""
    model = resnet18_cifar()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    net = model[1]
    for lname in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(net, lname)
        for i in range(len(layer)):
            layer[i] = _SafeBlock(layer[i])
    net.relu = nn.ReLU()
    return model.to(device).eval()
