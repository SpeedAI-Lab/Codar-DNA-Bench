#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TECTONIC=${TECTONIC:-"$HOME/.local/bin/tectonic"}
if [ ! -x "$TECTONIC" ]; then
  printf 'Tectonic binary not found: %s\n' "$TECTONIC" >&2
  exit 127
fi
for name in arxiv_main supplement; do
  "$TECTONIC" --outdir "$ROOT/manuscript" --keep-logs --keep-intermediates "$ROOT/manuscript/$name.tex"
done

# Render the TikZ schematic locally as well.
"$TECTONIC" --outdir "$ROOT/figures" --keep-logs --keep-intermediates "$ROOT/scripts/Figure1.tex"
