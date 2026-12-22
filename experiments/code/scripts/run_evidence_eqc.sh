#!/bin/bash
# Equal-compute backfill: same code, adds two-call-average and estimator-diagnostic columns.
cd "$(dirname "$0")/.." && export PYTHONPATH=.
until grep -q ALL_POWER_DONE ~/eri-runs/evidence_power.log; do sleep 300; done
PY="$HOME/eri-env/bin/python -W ignore scripts/eval_imagenet_evidence.py --out results/evidence_imagenet_eqc"
for m in resnet50 swin_t convnext_tiny; do $PY --model $m --seed 1 || echo "FAILED $m s1"; done
$PY --model resnet50 --seed 2 || echo "FAILED resnet50 s2"; echo ALL_EQC_DONE
