"""Batched explainers for tabular models (standardized inputs, so the zero
baseline is the training mean).

Declared settings: IG zero baseline 32 steps; DeepLIFT zero baseline;
DeepSHAP = DeepLiftShap with 64 training rows as background; GradientSHAP
16 samples over the same background; SmoothGrad 16 samples sigma = 0.2;
FeatureAblation replaces one feature at a time by 0 (the training mean).
Random / Constant are negative controls.
"""
import torch
from captum.attr import (Saliency, InputXGradient, IntegratedGradients, DeepLift,
                         DeepLiftShap, GradientShap, NoiseTunnel, FeatureAblation)


class TabExplainers:
    names = ["Saliency", "GradxInput", "IG", "DeepLIFT", "DeepSHAP", "GradientSHAP",
             "SmoothGrad", "FeatureAblation", "Random", "Constant"]
    stochastic = {"GradientSHAP", "SmoothGrad", "Random"}

    def __init__(self, model, background, seed=0):
        self.model, self.bg = model, background
        self.gen = torch.Generator().manual_seed(seed)
        self.const = None
        self.m = {"Saliency": Saliency(model), "GradxInput": InputXGradient(model),
                  "IG": IntegratedGradients(model), "DeepLIFT": DeepLift(model),
                  "DeepSHAP": DeepLiftShap(model), "GradientSHAP": GradientShap(model),
                  "SmoothGrad": NoiseTunnel(Saliency(model)), "FeatureAblation": FeatureAblation(model)}

    def __call__(self, name, x, target):
        x = x.detach().clone().requires_grad_(True)
        if name == "Saliency":
            a = self.m[name].attribute(x, target=target, abs=False)
        elif name == "GradxInput":
            a = self.m[name].attribute(x, target=target)
        elif name == "IG":
            a = self.m[name].attribute(x, baselines=torch.zeros_like(x), target=target, n_steps=32)
        elif name == "DeepLIFT":
            a = self.m[name].attribute(x, baselines=torch.zeros_like(x), target=target)
        elif name == "DeepSHAP":
            a = self.m[name].attribute(x, baselines=self.bg, target=target)
        elif name == "GradientSHAP":
            a = self.m[name].attribute(x, baselines=self.bg, target=target, n_samples=16, stdevs=0.0)
        elif name == "SmoothGrad":
            a = self.m[name].attribute(x, nt_type="smoothgrad", nt_samples=16, stdevs=0.2,
                                       target=target, abs=False)
        elif name == "FeatureAblation":
            a = self.m[name].attribute(x, baselines=0.0, target=target,
                                       perturbations_per_eval=min(64, x.shape[1]))
        elif name == "Random":
            a = torch.randn(x.shape, generator=self.gen)
        elif name == "Constant":
            if self.const is None:
                # fixed generator: the Constant control must be the same map for every
                # model/checkpoint/seed, independent of the explainer seed
                self.const = torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(2718))
            a = self.const.expand_as(x)
        else:
            raise ValueError(name)
        return a.detach()
