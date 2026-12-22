#!/bin/zsh
# After the main and seed-2 evaluation jobs finish, fill in the extra ckptsel epochs (26, 28, 29).
cd "$(dirname "$0")/.."
until grep -q ALL_EVAL_DONE ~/eri-runs/cifar/eval_stdout.log && grep -q SEED2_PARALLEL_DONE ~/eri-runs/cifar/eval_seed2_parallel.log; do sleep 120; done
for s in 0 1 2; do ~/eri-env/bin/python scripts/eval_cifar.py --seed $s --part ckptsel; done
echo CKPTSEL_EXTRA_DONE
