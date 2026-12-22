"""Batched explainers. Each returns attributions with the input's shape,
for the given target class, w.r.t. [0,1] pixels (normalization is in the model).

Declared settings: IG zero baseline 32 steps; DeepLIFT zero baseline;
GradientSHAP 16 samples with 64 training images as baselines;
SmoothGrad 16 samples, sigma = 0.1 (pixel units).
Random / Constant are negative controls.
"""
import torch
from captum.attr import (Saliency, InputXGradient, IntegratedGradients, DeepLift,
                         GradientShap, NoiseTunnel)


class Explainers:
    def __init__(self, model, background, seed=0, n_samples=16, ig_steps=32, internal_bs=1024,
                 sg_std=0.1):
        # defaults reproduce the main CIFAR-10 runs; the self-noise study varies n_samples
        self.n_samples, self.ig_steps, self.internal_bs, self.sg_std = n_samples, ig_steps, internal_bs, sg_std
        self.model = model
        self.bg = background
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.const = None
        self._sal = Saliency(model)
        self._ixg = InputXGradient(model)
        self._ig = IntegratedGradients(model)
        self._dl = DeepLift(model)
        self._gs = GradientShap(model)
        self._sg = NoiseTunnel(Saliency(model))

    names = ["Saliency", "GradxInput", "IG", "DeepLIFT", "GradientSHAP", "SmoothGrad",
             "Random", "Constant"]
    stochastic = {"GradientSHAP", "SmoothGrad", "Random"}

    def __call__(self, name, x, target):
        x = x.detach().clone().requires_grad_(True)
        if name == "Saliency":
            a = self._sal.attribute(x, target=target, abs=False)
        elif name == "GradxInput":
            a = self._ixg.attribute(x, target=target)
        elif name == "IG":
            a = self._ig.attribute(x, baselines=torch.zeros_like(x), target=target,
                                   n_steps=self.ig_steps, internal_batch_size=self.internal_bs)
        elif name == "DeepLIFT":
            a = self._dl.attribute(x, baselines=torch.zeros_like(x), target=target)
        elif name == "GradientSHAP":
            # Captum's GradientShap has no internal batching; split the n samples into
            # chunks that fit in memory and average them (same estimator: a sample mean).
            # For n <= chunk this is a single call, identical to the main runs.
            chunk = max(1, self.internal_bs // x.shape[0])
            a, done = 0, 0
            while done < self.n_samples:
                k = min(chunk, self.n_samples - done)
                a = a + k * self._gs.attribute(x, baselines=self.bg, target=target, n_samples=k, stdevs=0.0)
                done += k
            a = a / self.n_samples
        elif name == "SmoothGrad":
            a = self._sg.attribute(x, nt_type="smoothgrad", nt_samples=self.n_samples,
                                   nt_samples_batch_size=max(1, min(self.n_samples, self.internal_bs // x.shape[0])),
                                   stdevs=self.sg_std,
                                   target=target, abs=False)
        elif name == "Random":
            a = torch.randn(x.shape, generator=self.gen).to(x.device)
        elif name == "Constant":
            if self.const is None:
                # fixed generator: the Constant control must be the same map for every
                # model/checkpoint/seed, independent of the explainer seed
                self.const = torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(2718)).to(x.device)
            a = self.const.expand_as(x)
        else:
            raise ValueError(name)
        return a.detach()
