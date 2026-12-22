#!/bin/bash
# Real-ImageNet independent-outcome test; waits for the realistic run if it is active.
cd "$(dirname "$0")/.." && export PYTHONPATH=.
while pgrep -f run_realistic.sh >/dev/null; do sleep 120; done
for m in resnet50 swin_t convnext_tiny; do
  ~/eri-env/bin/python -W ignore scripts/eval_imagenet_evidence.py --model $m "$@" || echo "FAILED $m"
done; echo ALL_EVIDENCE_DONE
