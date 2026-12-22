#!/bin/bash
cd "$(dirname "$0")/.." && export PYTHONPATH=.
until grep -q ALL_REFERENCE_DONE ~/eri-runs/reference.log; do sleep 120; done
for s in 0 1 2; do ~/eri-env/bin/python -W ignore scripts/eval_cifar_m_twocall.py --seed $s || echo "FAILED $s"; done; echo ALL_MTWO_DONE
