# ERI ICML 2027 — final audited source

Main file: `main.tex`; template `icml2027.sty`; references `refs.bib` and retained `main.bbl`.
Compile in Overleaf with pdflatex and BibTeX. For a local pdflatex-only build, `main.bbl` is included.

Changes from latest MLP+CNN manuscript:
- Restored accessible approved-abstract style while retaining precise results and limitations.
- Explained *why* stability confounding matters in the Introduction.
- Corrected combined n=4 introduction figure to 60/60 versus 1/60.
- Added independently reproduced ranking margins, independent Monte Carlo checks, and finite-budget qualification in Appendix T.
- Emphasized that equal-budget averaging recovers all winners at n=64; clarification of finite-budget gain.
- Clarified attribution magnitude in line with coauthor feedback and removed a strong ranking inference.

No existing figures, bibliography data, table values, underlying experiments, or model checkpoints were changed. All 18 figure files match the earlier source by SHA256. Main research pages end on page 8; references start on page 9 after the Impact Statement. Total compiled PDF: 51 pages.

The exact-reference MLP/CNN findings validate the pooled relative-sensitivity target, not every normalized directional ERI-S score. They are conditional on six trained Digits models; 180 repeated evaluations are not 180 independent training runs.

A complete formal independent validation across arbitrary deep models or configurations has not been established. No new experiments were run during this editorial revision.
