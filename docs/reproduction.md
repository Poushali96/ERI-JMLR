# Reproduction guide

The primary LaTeX root is `source/main.tex`; the old source-level readmes are retained historical notes, not v8 instructions.

## v8 official SHAP and reference-family audit

```bash
python -m pip install -r evidence/requirements.txt -r evidence/eri_v8/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evidence/eri_v8/official_shap.py
python evidence/eri_v8/reference_audit.py
python evidence/eri_v8/plot_v8.py
```

These overwrite local output CSVs/figures. Work in a copy or new branch, not the frozen archive. The SHAP comparison is official grouped KernelExplainer, not official LIME/RISE. Seeds and all selection rules are specified in the script. The reference audit operates on saved v7 seed-level results; it is not an independent experiment.

## Earlier executable studies

- `evidence/eri_v7/`: `PROTOCOL.md`, `dm_protocol.md`, `r_protocol.md`, `t_protocol.md`; run `run.py`, `analyze.py`, `run_dm.py` (seed argument), `analyze_dm.py`, `run_r.py`, `run_t.py`, `plot_v7.py`. Check command-line arguments and protocols before launching. Network inputs are needed for `run_t.py`.
- `evidence/eri_v6/`: see `V6_README.md`; restore exact network inputs first.
- `evidence/eri_v4/`, `evidence/eri_v5_selective/`, `evidence/eri_window/`: prior saved protocols, scripts and evidence. Some depend on previously saved intermediate windows or prior archives; see their paths and checksums.
- `source/verification_code/`: historical verification code included as supplied. It is not a single complete all-tables reproduction workflow.

## Version and data integrity

The exact original v7 working tree is archived separately as `ERI_JMLR_v7_frozen_checkpoint.zip`. `V7_ORIGINAL_SHA256SUMS.txt` describes that original tree, not the modified v8 tree; `V6_SHA256SUMS.txt` describes the v6 archive, and `FROZEN_EXTERNAL_SHA256.txt` lists earlier archive hashes. Use the original archives to check those manifests. The separate network-input ZIP contains the original exact inputs for the included later network scripts. The v8 release manifest describes this package at delivery, before any re-execution. The original ICML source, v1/v2/v4/v6 archives and v5 selective audit remain separate preserved dependencies. GitHub CI is configured but not remotely executed here. Local unit tests, new pilot, figure build and LaTeX compile are verified; historical full reproduction from a fresh checkout is outstanding.
