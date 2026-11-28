# ERI v9 reproducibility guide

## Scope
The frozen main branch is e0aa88d2d2bd037c819601596de35ee03d504ff8.
Use development-v9 for journal-only changes. The reference successful run is
46108139094, commit d49b96be3ebabad5d79fe5dbb946d43f55356183.
Its 12 artifact ZIPs include experimental CSVs and both manuscript builds.
Newer source changes require a separate build and audit.

## Install and test
From a fresh checkout, use Python 3.11 and a virtual environment:
```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e software 'numpy==1.26.4' 'scipy==1.13.1' 'scikit-learn==1.5.2' 'pandas==2.2.3' 'lime==0.2.0.1' 'shap==0.46.0'
python -m unittest discover -s software/tests -v
python -m unittest discover -s software/integration -v
```
The original CI uses Python 3.13 for some jobs; use exact per-job environments
in .github/workflows/ci.yml for replication, not this convenience environment.
Record pip freeze, Python version, platform, seed and source commit.

## Regenerate evidence
Run each evidence/eri_v9 Python script with the dependencies in its CI job.
The scripts write CSVs and emit summaries. They use public sklearn datasets
or synthetic constructions. These are exploratory, dependent repeated
evaluations, not independently sampled population trials.

## Build manuscript
Install TeX Live latex-extra, science, fonts-recommended and cm-super.
Run bash scripts/build_paper.sh for main.tex. For the official-style draft:
```sh
cd source
cp main.bbl jmlr_draft.bbl
for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error jmlr_draft.tex || exit 1; done
```
This reuses the frozen bibliography; if citations change, regenerate with BibTeX.
Check logs for missing references and overfull boxes. Visually inspect all pages.

## Archive
The archive-v9 workflow downloads the original ZIP bytes of run 46108139094,
verifies GitHub's SHA256 digests, tests ZIP integrity and commits the archive
on development-v9. Verify execution before relying on the archive.
After successful archival:
```sh
cd evidence/archives/run-46108139094
sha256sum -c SHA256SUMS
```
Checksums verify bytes, not correctness of scientific claims. The frozen v8
SHA256SUMS.txt is not the manifest for modified v9 source.

## Known limitations
No independent coauthor validation or independent lab replication.
No universal estimator superiority. D is reference sensitive, R is controlled
alignment, T monitoring is not consecutive-input T, and certificates often abstain.
