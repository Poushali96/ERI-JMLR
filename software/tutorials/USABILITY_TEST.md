# Independent ERI-Bench usability evaluation

Participant: researcher not involved in implementing ERI-Bench.
Candidate commit and wheel SHA-256: record before starting.
OS, Python version, environment manager: record.

## Tasks
1. Download the private candidate and validate SHA256SUMS.
2. Create a fresh virtual environment and install the wheel. Record elapsed time, commands and errors.
3. Follow README instructions and execute five_axes.py and five_axes.ipynb.
4. Install documented LIME dependencies and execute real_model_lime.py. Confirm JSON, CSV and HTML reports.
5. Repeat with the same seed and compare numerical results. Record any nondeterminism.
6. Supply one independently chosen classifier and valid paired inputs. Declare target, axis, alignment and admissibility protocol.
7. Explain the difference between operational self-noise and corrected expected-map distance, coverage and defined rate, and why undefined values must not become zero.
8. Describe whether the confidence certificate applies and whether ERI implies faithfulness.

## Report
For each task: pass / partial / fail, time, commands, observed result, assistance needed, severity of issue. Include candidate SHA, environment, and reproducibility differences. Rate installation, documentation, API clarity and diagnostic interpretation on a 1–5 scale. List suggested fixes and whether you would reuse the package.

Do not include sensitive data or credentials. Return results privately. An independent participant must complete the evaluation; automated CI is not a substitute.
