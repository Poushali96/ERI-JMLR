#!/bin/bash
# Builds main.pdf and supplement.pdf (they cross-reference each other).
set -e
for k in 1 2; do for f in main supplement; do pdflatex -interaction=nonstopmode $f >/dev/null || true; bibtex $f >/dev/null || true; done; done
for k in 1 2; do for f in main supplement; do pdflatex -interaction=nonstopmode -halt-on-error $f >/dev/null; done; done
