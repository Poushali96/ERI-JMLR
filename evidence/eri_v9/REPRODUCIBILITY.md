# Reproducibility of the eri_v9 studies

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

## Known limitations
No independent coauthor validation or independent lab replication.
No universal estimator superiority. D is reference sensitive, R is controlled
alignment, T monitoring is not consecutive-input T, and certificates often abstain.
