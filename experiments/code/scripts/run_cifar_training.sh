#!/bin/zsh
# Trains seeds 0,1,2 one after another; safe to re-run (resumes).
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  [ -f ~/eri-runs/cifar/seed$s/DONE ] && continue
  ~/eri-env/bin/python scripts/train_cifar.py --seed $s --epochs 30 --save-from 15 || exit 1
done
