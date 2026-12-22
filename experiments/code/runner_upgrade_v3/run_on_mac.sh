#!/bin/bash
# ERI new experiments. Execute in the original ERI-Bench-v2 repo root.
# Default mode is smoke test: does not begin full expensive queue by accident.
set -euo pipefail
MODE="${1:-smoke}"
if [[ ! -d eribench || ! -f scripts/eval_imagenet.py ]]; then
  echo 'ERROR: run from ERI-Bench-v2 root (containing eribench/ and scripts/).' >&2; exit 2
fi
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p results/matched_v3 results/intervention_v3
LOG=results/upgrade_v3.log
exec > >(tee -a "$LOG") 2>&1
printf 'mode=%s start=%s\n' "$MODE" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo 'CAUTION: Your Mac has 16 GB RAM; run only one experiment process.'
python - <<'PY'
import torch,captum,torchvision,sklearn,pandas
print('torch',torch.__version__,'torchvision',torchvision.__version__,'MPS?',torch.backends.mps.is_available())
PY
case "$MODE" in
  smoke)
    python "$SCRIPT_DIR/eval_imagenet_matched.py" --model resnet50 --seed 1 --n 12 --draws 2 --bs 2 --internal-bs 8 --explainers Saliency,GradxInput --out results/matched_v3_smoke
    ;;
  matched)
    # First run replicated ImageNetV2 subsets at one fixed sigma, then expanded severities.
    # Missing model variants can be deliberately added separately; never silently skip.
    for model in resnet50 densenet121 convnext_tiny swin_t; do
      for seed in 1 2 3; do
        for sigma in 0.01 0.03 0.05 0.10; do
          python "$SCRIPT_DIR/eval_imagenet_matched.py" --model "$model" --seed "$seed" --sigma "$sigma" --n 150 --draws 5 --bs 4 --internal-bs 16 --out results/matched_v3
        done
      done
    done
    ;;
  intervention)
    for seed in 0 1 2; do
      python "$SCRIPT_DIR/eval_planted_intervention.py" --seed "$seed" --n 300 --draws 4 --bs 4 --internal-bs 16 --out results/intervention_v3
    done
    python "$SCRIPT_DIR/summarize_independent_outcome.py" --root results/intervention_v3
    ;;
  full)
    "$0" matched
    "$0" intervention
    ;;
  *) echo 'Modes: smoke | matched | intervention | full' >&2; exit 2 ;;
esac
printf 'DONE=%s %s\n' "$MODE" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
