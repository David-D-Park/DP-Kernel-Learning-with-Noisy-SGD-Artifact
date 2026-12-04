#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON_BIN="${PYTHON:-python}"

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/new-output-directory" >&2
  exit 2
fi

OUT="$1"
mkdir -p -- "$OUT"
OUT="$(cd -- "$OUT" && pwd -P)"
case "$OUT" in
  "$ROOT"|"$ROOT"/*)
    echo "Choose an output directory outside the artifact: $ROOT" >&2
    exit 2
    ;;
esac
if [[ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Output directory must be empty: $OUT" >&2
  exit 2
fi

export MPLBACKEND=Agg
export MPLCONFIGDIR="$OUT/.matplotlib"
mkdir -p -- "$MPLCONFIGDIR"
"$PYTHON_BIN" "$ROOT/reproduce.py" smoke
"$PYTHON_BIN" "$ROOT/tests/smoke_opendp.py"
"$PYTHON_BIN" "$ROOT/reproduce.py" tables --out "$OUT/tables"
"$PYTHON_BIN" "$ROOT/reproduce.py" plots --out "$OUT/plots"

echo "PASS: reviewer replay and figure generation complete"
echo "Tables: $OUT/tables"
echo "Figures: $OUT/plots"
