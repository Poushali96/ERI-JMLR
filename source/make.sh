#!/bin/bash
# Builds main.pdf and supplement.pdf. The documents cite each other's numbers, which are stored in
# labels_main.tex and labels_supplement.tex. Each document therefore also compiles on its own
# (for example on Overleaf). Run this script after changing sections, tables, or statements.
set -e
for k in 1 2 3; do
  for f in main supplement; do
    pdflatex -interaction=nonstopmode $f >/dev/null || true
    [ $k = 3 ] || bibtex $f >/dev/null || true
  done
  python3 make_labels.py
done
for i in 1 2; do for f in main supplement; do pdflatex -interaction=nonstopmode -halt-on-error $f >/dev/null; done; done
