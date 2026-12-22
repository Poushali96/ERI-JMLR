#!/bin/zsh
# HAR, EEG Eye State and Synthetic, seeds 0-9, on CPU. Safe to re-run (skips finished seeds).
cd "$(dirname "$0")/.."
for ds in synth eeg har; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    ~/eri-env/bin/python scripts/run_tabular.py --dataset $ds --seed $s --threads 3 2>&1 | grep -E "finished|already|Error|Traceback" || echo "FAILED $ds $s"
  done
done
echo ALL_TABULAR_DONE
