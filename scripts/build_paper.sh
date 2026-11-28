#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/source"
for pass in 1 2 3; do
  log="/tmp/eri-jmlr-pass${pass}.log"
  if ! pdflatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex > "$log" 2>&1; then
    cat "$log" >&2
    exit 1
  fi
done
if grep -Eq 'There were undefined references|Citation .* undefined|Reference .* undefined' main.log; then
  echo "Unresolved citations or references; inspect source/main.log" >&2
  exit 1
fi
printf 'Compiled %s/source/main.pdf\n' "$ROOT"
