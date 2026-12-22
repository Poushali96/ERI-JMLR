#!/bin/bash
cd "$(dirname "$0")/.." && export PYTHONPATH=.
for m in resnet50 convnext_tiny; do ~/eri-env/bin/python -W ignore scripts/eval_imagenet_reference.py --model $m || echo "FAILED $m"; done; echo ALL_REFERENCE_DONE
