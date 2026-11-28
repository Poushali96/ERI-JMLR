# ERI-JMLR v6 — separate working development

All prior checkpoints remain unchanged. The v4 checkpoint and v5 selective audit are external preserved dependencies, identified by FROZEN_EXTERNAL_SHA256.txt. The v4 internal manifest (9 entries) matches the archived members and current workspace files; the v5 experiment files and predictions match their archived copies. 76 pre-existing LaTeX, style, bibliography and figure source files in v3 match the v6 copy byte-for-byte, excluding main.tex/main.pdf; main.tex adds one input command. The original ICML ZIP is also identified by hash. This package is not a submission-ready official JMLR layout.

## New source and evidence
- source/main.tex: Overleaf root, with added sec_temporal_v6.tex.
- source/sec_temporal_v6.tex: temporal replicate mean/variance proof, conditional bounded sequential alarm proof, v4/v5 follow-up summary, two experimental studies and failure analysis.
- source/figures_v6: two six-panel PDF figures generated from CSVs.
- evidence/eri_v6: executable experiments, audit and day/seed summary CSVs, plots and run logs.
- evidence/eri_v4 and evidence/eri_v5_selective: preserved files from previous experiments.
- evidence/nordicdat.csv, evidence/eri_next/dedup.csv, evidence/eri_window/run.py: exact data and reused preprocessing implementation for new experiments. The raw CICV5G archive and earlier experiment evidence are retained externally in the earlier supplied packages and checkpoints.

## Reproduction
In a copy of this directory, run:
```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evidence/eri_v6/run.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evidence/eri_v6/update_test.py
python evidence/eri_v6/plot.py
python evidence/eri_v6/plot_updates.py
```
The scripts save results in their own directory. The first test uses a fixed model on adjacent inputs (13 days); the second uses old and new scheduled retraining models on identical inputs (12 eligible days). The second test omits the first NordicDat test day because fewer than 16 admissible rows are available. The reference is independently estimated with 512 SmoothGrad draws per endpoint, not exact population truth. The experimental budget is n draws per replicate and 2n total per endpoint for both compared scores. A fixed standard deviation of 0.5 in standardized feature coordinates is used; no test-driven noise-level sweep is claimed. Evaluation is descriptive over days and explainer seeds; the actual inputs and outcomes are recorded historical measurements, but explainer randomness and update interventions are controlled. No genuine deployed-model update logs or independent external longitudinal replication are included. Pointwise and block AUROC discriminate comparison types, not harmful explanation changes. Block scores use 16 selected observations, not elapsed-time windows; no session boundaries are enforced in those blocks. Predictors are sometimes weak or single-class on the evaluated prefix. Corrected estimates are not clipped. The bounded sequential alarm detects none of the update paths and is not a successful practical detector. No changes to ERI-S/M/D/R or original ERI-T definitions are proposed. The new raw population change statistic is distinct from the directional population ERI-T estimand.

## Build
`cd source` then `pdflatex -interaction=nonstopmode -halt-on-error main.tex` twice (existing BBL included). Use the normal bibliography build on Overleaf. The 83-page PDF compiled; new proof, table and figure pages were rendered and inspected. Inherited appendix overfull boxes and generic journal layout remain. The comprehensive novelty audit, external longitudinal validation and calibrated probability/anytime power improvements remain open. The frozen archives are retained separately; older historical experimental reproduction requires those archives and their listed dependencies.
