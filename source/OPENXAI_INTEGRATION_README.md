# ERI ICML 2027 — Controlled OpenXAI integration verification

## Inclusion decision
**Include as supporting appendix evidence only.** One short sentence was inserted in the main Introduction, and one supporting subsection in the appendix. No original images or figures were changed, and no existing theorem or primary experiment was modified.

## Independent numerical verification
- Compared two supplied diagnostic ZIPs: SHA-256 checksums identical.
- Recomputed archived 900-row summary with `analyze_diagnostic.py`: mean log ratio **7.63181465**, input-cluster 95% bootstrap CI **[7.551365, 7.711433]**, median of individual ratios **2080.8087**; log-mean contrast **7.648015**. Different estimands are not conflated.
- Independently reconstructed all **1,800** condition-specific RIS maxima from the archived attribution maps, fixed neighbors, and NumPy arithmetic using `verify_saved.py`; largest relative discrepancy **4.0192 × 10^-7**.
- All 900 input/seed records in each condition had positive RIS; zero invalid pairs in the saved records. The independent pair score exceeded the shared score for every saved input–neighbor pair.
- Cluster bootstrap preserves each input's three seed blocks; 10,000 resamples. It does not quantify uncertainty across new neighbor realizations or checkpoints.
- Saved reports and source code establish the coupling intervention, but we did not rerun HELOC inference. Full independent model-level replication would require the original checkpoint and dataset files, which are not bundled in this output package.

## Historical provenance
The 2024 OpenXAI revision reports HELOC SmoothGrad log RIS **10.96**, matching the earlier local reproduction **10.98**. The historical 2022 leaderboard reports **-3.11** under a different protocol. Multiple version-dependent changes are documented, and the original execution path remains unresolved; the controlled coupling intervention does not explain the historical gap.

## Statistical interpretation
Independent and aligned shared SmoothGrad draws maintain the same marginal sampling distributions but have different cross-input error covariance. Revised OpenXAI RIS combines relative attribution differences and a maximum over neighbors; it is not identical to ERI's corrected squared components. The shared-noise RIS score is not an unbiased population estimate; this intervention does not prove that independent sampling is wrong or establish an ERI correction advantage on HELOC.

## Minimal edits
1. `main.tex`: One sentence after the sampling-budget discussion in the Introduction, referring to the appendix diagnostic.
2. `appendix.tex`: One compact subsection, `\label{app:openxai}`, recording protocol, primary statistics, numeric verification, and limitations; `\FloatBarrier` prevents an earlier table from interrupting the new subsection.
3. `refs.bib`: Added a version-specific reference to OpenXAI arXiv v5 (13 March 2024).

## Compilation and asset integrity
- Successfully rebuilt with `pdflatex`/`bibtex` using the supplied ICML style.
- **46 pages**, same as the fully rebuilt baseline; main body ends on **page 8**, Impact Statement begins on page 9.
- All **18 pre-existing figure PDFs** are byte-identical to the input source archive.
- Bibliography and cross-references resolve; no undefined citation/reference warnings detected.
- Visually inspected main-text pages and appendix pages 45–46 for layout and float placement.
- No manuscript repository was supplied; no Git commit was created.

## Remaining limitations
One HELOC checkpoint, the first 300 ordered inputs, a single saved neighborhood realization and three attribution seeds. The effect can be substantial at very small RIS denominators. It is evidence of operational measurement sensitivity, not a universal ranking, not a validated population RIS, not a demonstration of correction superiority, and not a causal explanation for the 2022–2024 leaderboard difference.
