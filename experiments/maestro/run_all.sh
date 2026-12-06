#!/bin/bash
# Runs the Algorithm 2 runs of the application one after another on this machine's GPU: the base run, the two
# reweighted runs of each of the six composer groups and, last, the half-step check. Finished runs are skipped.
#
#   bash experiments/maestro/run_all.sh                          # all runs
#   bash experiments/maestro/run_all.sh g3_plus g3_minus         # a subset, e.g. to share the work between two GPUs
#
# Keep the two runs of a group on the same machine: their difference is a derivative.
set -euo pipefail
PYTHON=${PYTHON:-python}
BODY=${BODY:-raw/maestro/pretrain/body.pt}
FLOW=${FLOW:-results/maestro/flow.json}
OUT=${OUT:-results/maestro/runs}
EPS=0.05

if [[ $# -gt 0 ]]; then
  runs=("$@")
else
  runs=(base)
  for g in 0 1 2 3 4 5; do runs+=("g${g}_plus" "g${g}_minus"); done
  runs+=(halfstep)
fi
mkdir -p "$OUT"
for name in "${runs[@]}"; do
  if [[ -e "$OUT/$name.json" ]]; then echo "skip $name"; continue; fi
  case "$name" in
    base)     extra=() ;;
    halfstep) extra=(--steps "$("$PYTHON" -c "import json; print(2 * json.load(open('$FLOW'))['N'])")") ;;
    g?_plus)  extra=(--reweight-group "${name:1:1}" --eps "$EPS") ;;
    g?_minus) extra=(--reweight-group "${name:1:1}" --eps "-$EPS") ;;
    *) echo "unknown run $name" >&2; exit 1 ;;
  esac
  echo "$(date) start $name"
  "$PYTHON" -m experiments.maestro.run_shape --body "$BODY" --flow "$FLOW" --out "$OUT/$name" ${extra[@]+"${extra[@]}"}
done
