# Code of the main experiments

Everything in the paper is computed by these scripts.
- `eribench/protocol.py`: the ERI distance, the admissibility rule and the Yeh et al. comparators (implemented once).
- `eribench/noisecorr.py`: the noise-corrected estimator (Proposition 2).

## Setup
Python 3.11, PyTorch ≥ 2.2, torchvision, captum ≥ 0.7, numpy, pandas, scipy, scikit-learn, matplotlib.

Data goes in `$ERI_DATA` (default `~/eri-data`):
- CIFAR-10 is downloaded automatically.
- UCI HAR goes in `har/UCI HAR Dataset/`.
- The UCI EEG Eye State file goes in `eeg_eye/eeg_eye_state.arff`.
- ImageNetV2 matched-frequency goes in `imagenetv2/imagenetv2-matched-frequency-format-val/`.

## Reproduce
```
# CIFAR-10 (GPU; CUDA or Apple MPS)
for s in 0 1 2; do python scripts/train_cifar.py --seed $s; done
for s in 0 1 2; do for p in final modelevo ckptsel; do python scripts/eval_cifar.py --seed $s --part $p; done; done
for s in 0 1 2; do python scripts/eval_cifar_relstab.py --seed $s; done
# self-noise sweep (Figure 1, Table 5)
for s in 0 1 2; do python scripts/eval_selfnoise.py --dataset cifar --seed $s; done
bash scripts/run_selfnoise_seeds.sh        # ImageNet: 4 models x 5 seeds x 50 images
python scripts/sim_estimators.py            # Monte-Carlo check of the estimators (CPU)
# ImageNet, five models; see scripts/run_imagenet_all.sh for the exact settings
bash scripts/run_imagenet_all.sh
# ImageNet matched study over sigma and the planted model-reliance check
PYTHONPATH=. bash runner_upgrade_v3/run_on_mac.sh matched
PYTHONPATH=. bash runner_upgrade_v3/run_on_mac.sh intervention
# independent-outcome test: evidence moved in the planted models
for s in 0 1 2; do python scripts/eval_intervention2.py --seed $s; done
# realistic perturbations on ImageNetV2 (brightness, contrast, blur, JPEG, shift)
bash scripts/run_realistic.sh
bash scripts/run_evidence_imagenet.sh        # model-only evidence test on real ImageNet models (seed 1)
bash scripts/run_evidence_power.sh           # replication: seed 2, and SmoothGrad/GradientSHAP at n=4 (seeds 1, 2)
bash scripts/run_evidence_eqc.sh             # seed-1 rerun with two-call-average columns (equal compute)
# planted features
for s in 0 1 2; do python scripts/planted_train.py --seed $s; python scripts/planted_eval.py --seed $s; done
# HAR, EEG eye state, synthetic (CPU)
for d in synth eeg har; do for s in $(seq 0 9); do python scripts/run_tabular.py --dataset $d --seed $s; done; done
# tables and figures
python scripts/aggregate.py
python scripts/aggregate_relstab.py
python scripts/make_paper_assets.py --paper <paper dir>
python scripts/make_selfnoise_assets.py --paper <paper dir>
python scripts/make_figures.py --paper <paper dir>     # Figures 1-3 (shared style: scripts/figstyle.py)
python scripts/analyze_matched.py --paper <paper dir>
python scripts/analyze_thresholds.py --paper <paper dir>
python scripts/analyze_reference.py --paper <paper dir>
python scripts/analyze_intervention2.py --paper <paper dir>
python scripts/make_sim_table.py --paper <paper dir>
python scripts/analyze_realworld.py --paper <paper dir>   # natural perturbations + real-model evidence test
python scripts/analyze_replication.py --paper <paper dir> # replication, Holm family, coverage, low-SNR (plan: ANALYSIS_PLAN_power.md)
python scripts/analyze_heldout.py --paper <paper dir>     # held-out review audit at 20% and 50% budgets
python scripts/make_result_figures.py --paper <paper dir> # Figures: natural perturbations, replication, seeds, low-SNR, review
python scripts/make_intro_figure.py --paper <paper dir>   # Figure 1 (computes 32 ResNet-50 SmoothGrad maps; GPU, ~2 min)
```

All scripts resume from finished files.

What `results/` contains:
- **Included:** the per-sample files for the self-noise, ImageNet, matched, planted and model-reliance experiments, plus the aggregated tables in `results/tables/`.
- **Also included:** the per-sample CIFAR-10 files for the final evaluation and the per-seed summaries (`S.csv`, `model_summary.csv`) of CIFAR-10 and the tabular data, so that the last block of commands rebuilds every table and figure without rerunning any experiment (checked in a clean folder: all tables are byte-identical).
- **Not included (size):** the remaining per-sample CIFAR-10 and tabular files (checkpoint and model-evolution runs). The commands above produce them.

Stochastic explainers (SmoothGrad, GradientSHAP) draw fresh Monte-Carlo samples on every run, so their per-pair values reproduce in distribution, not bit-exactly; deterministic explainers and all model-only outcomes reproduce exactly.
