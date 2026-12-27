#!/bin/sh
set -eu
cd "$(dirname "$0")/manuscript"
for n in arxiv_main supplement; do
  for pass in 1 2 3; do
    pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -recorder "$n.tex"
    if [ "$pass" = 1 ] && [ "$n" = arxiv_main ]; then bibtex "$n"; fi
  done
done
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory=../figures ../scripts/Figure1.tex
