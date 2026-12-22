#!/bin/zsh
# Waits for each seed's training to finish, then runs all three evaluation parts.
# Safe to re-run: finished per-explainer CSVs are skipped.
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  while [ ! -f ~/eri-runs/cifar/seed$s/DONE ]; do sleep 120; done
  for part in final modelevo ckptsel; do
    ~/eri-env/bin/python scripts/eval_cifar.py --seed $s --part $part || echo "FAILED seed $s part $part"
  done
done
echo ALL_EVAL_DONE
