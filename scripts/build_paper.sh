#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/source"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /tmp/eri-jmlr-pass1.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /tmp/eri-jmlr-pass2.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /tmp/eri-jmlr-pass3.log
if grep -Eq 'There were undefined references|Citation .* undefined|Reference .* undefined' main.log; then
  echo "Unresolved citations or references; inspect source/main.log" >&2
  exit 1
fi
printf 'Compiled %s/source/main.pdf\n' "$ROOT"
