#!/bin/bash
# Realistic-perturbation matched runs on ImageNetV2 (4 models x 5 families, seed 1).
cd "$(dirname "$0")/.." && export PYTHONPATH=.
for m in resnet50 densenet121 convnext_tiny swin_t; do for f in brightness contrast blur jpeg shift; do
  ~/eri-env/bin/python -W ignore scripts/eval_imagenet_realistic.py --model $m --family $f "$@" || echo "FAILED $m $f"
done; done; echo ALL_REALISTIC_DONE
