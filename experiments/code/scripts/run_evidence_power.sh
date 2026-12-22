#!/bin/bash
# Power follow-up (planned 2026-11-25, before seeing results): seed 2 of the same design,
# plus stochastic explainers at n=4 samples (seeds 1, 2), where self-noise is largest.
cd "$(dirname "$0")/.." && export PYTHONPATH=.
PY="$HOME/eri-env/bin/python -W ignore scripts/eval_imagenet_evidence.py"
for m in resnet50 swin_t convnext_tiny; do $PY --model $m --seed 2 || echo "FAILED $m s2"; done
for s in 1 2; do for m in resnet50 swin_t convnext_tiny; do
  $PY --model $m --seed $s --n-samples 4 --explainers SmoothGrad,GradientSHAP --out results/evidence_imagenet_n4 || echo "FAILED $m n4 s$s"
done; done; echo ALL_POWER_DONE
