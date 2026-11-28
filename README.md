# Explanation Reliability Index (ERI) — JMLR research repository v8

**Status:** versioned working manuscript and local research reference implementation. Not a submitted, accepted, or fully validated JMLR paper. This package is suitable for initializing a **private** GitHub repository. Public release requires approval from all relevant authors and data/software rights review. No existing ICML or frozen v2–v7 research files have been overwritten.

## What is included

- `source/main.tex`: full v8 manuscript, with original five-axis material, earlier figures, bibliography and proofs; v8 adds `sec_v8.tex` and `figures_v8/`.
- `source/main.pdf`: compiled working manuscript. The layout remains the inherited generic journal layout, not an official JMLR template.
- `software/`: installable Python reference core and 25 unit tests; all original v7 functions retained, plus finite-reference-family utilities.
- `evidence/`: executable experiments, protocols, saved results and figures' generation scripts for v4–v8. Older experiments also use separate frozen archives (see `docs/reproduction.md`).
- `V7_ORIGINAL_SHA256SUMS.txt`: checksums of the original v7 working tree (excluding caches), retained in a separate checkpoint archive.
- `NETWORK_INPUT_SHA256SUMS.txt`: exact two network inputs, supplied separately for local reproduction and excluded from Git.
- `SHA256SUMS.txt`: checksums of packaged files as delivered.
- `.github/workflows/ci.yml`: CI definition for software tests, figure regeneration and manuscript compilation; local checks were executed, remote CI has not yet run.

## Quick start (from repository root)

Use Python 3.13 for the recorded experimental environment. The numerical core alone supports Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r evidence/requirements.txt -r evidence/eri_v8/requirements.txt
python -m pip install -e software
python -m unittest discover -s software/tests -v
python evidence/eri_v8/reference_audit.py
python evidence/eri_v8/plot_v8.py
bash scripts/build_paper.sh
```

The manuscript includes its `.bbl` file, so a local `pdflatex`-only build is supported. For edited references, regenerate the bibliography with BibTeX before rebuilding. Do not remove existing negative results or alter the frozen definitions.

## New v8 results

Official SHAP 0.50.0 KernelExplainer on Digits and WDBC, with twelve fixed coordinate groups, two model seeds, three evaluated pairs per setting and three budgets: 144 test records, twelve underlying pairs. Corrected RMSE beats two-call averaging in four of six dataset–budget cells, but beats a larger pooled refit in only one. The finite-budget target is estimated with twelve independent reference calls, not an exact population oracle. LIME and RISE remain equation-based implementations in v7; their official/full implementations are not replicated here.

The ERI-D reference-family audit uses the prior three-seed Digits study. Contrast, occlusion and salt-pepper have positive mean correlation advantages over input distance across all four specified reference fills. Blur, Gaussian noise and brightness do not. A finite-family simultaneous bound is provided for independent bounded paired losses; it is **not** applied as a confidence interval to those overlapping split-level correlation summaries. The original CIFAR-10 validation failure remains unchanged.

## Reproduction and release boundaries

Read `docs/reproduction.md`, `docs/data_provenance.md`, and `docs/release_checklist.md`. The exact network inputs must be restored separately to reproduce the network training experiments. Some earlier published-table dependencies live in the preserved historical archives; the entire historical pipeline has not been independently rerun from a fresh clone. This package is not a Quantus plugin, and its software cannot certify deployment safety or causal faithfulness.

## GitHub setup

Initialize locally and use a new empty private repository (no remote writes have been performed):

```bash
git init -b main
git add .
git status --short
git commit -m "ERI JMLR v8 research checkpoint"
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

Review the staged files before committing. Do not publish the separate network-input archive or the private frozen checkpoint without confirming redistribution rights. A project license has not been selected on behalf of the authors. See `docs/release_checklist.md`.
