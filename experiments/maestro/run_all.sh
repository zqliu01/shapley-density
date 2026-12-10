#!/bin/bash
# Runs the Algorithm 2 runs of the application one after another on this machine's GPU: the base run, the two
# reweighted runs of each of the six composer groups and, last, the half-step check.
#
#   bash experiments/maestro/run_all.sh                          # all runs
#   bash experiments/maestro/run_all.sh g3_plus g3_minus         # a subset, e.g. to share the work between two GPUs
#   FORCE=1 bash experiments/maestro/run_all.sh                  # make the runs again and replace their outputs
#
# A run is skipped when its output exists and its record shows the sample, the pretrained body, the horizon, the
# number of steps and the reweighting that are requested now (run_shape.py --check), so that an interrupted series
# can be resumed. An output in $OUT that was computed from anything else stops the script, unless FORCE=1 is given.
#
# With FORCE=1 the runs are made in $OUT/fresh and replace the outputs in $OUT together, once all of them are
# complete: no existing output is lost if a run fails, and an interrupted series is resumed by the same command.
# What is found in $OUT/fresh is checked in the same way, and made again if it belongs to another request.
#
# Keep the two runs of a group on the same machine: their difference is a derivative.
set -euo pipefail
PYTHON=${PYTHON:-python}
BODY=${BODY:-raw/maestro/pretrain/body.pt}
FLOW=${FLOW:-results/maestro/flow.json}
OUT=${OUT:-results/maestro/runs}
FORCE=${FORCE:-0}
EPS=0.05

if [[ $# -gt 0 ]]; then
  runs=("$@")
else
  runs=(base)
  for g in 0 1 2 3 4 5; do runs+=("g${g}_plus" "g${g}_minus"); done
  runs+=(halfstep)
fi
if [[ ! -e "$BODY" ]]; then echo "no pretrained body at $BODY; run make maestro-pretrain first" >&2; exit 1; fi
if [[ "$FORCE" == 1 ]]; then dest="$OUT/fresh"; else dest="$OUT"; fi
mkdir -p "$dest"
skipped=0
for name in "${runs[@]}"; do
  case "$name" in
    base)     extra=() ;;
    halfstep) extra=(--steps "$("$PYTHON" -c "import json; print(2 * json.load(open('$FLOW'))['N'])")") ;;
    g?_plus)  extra=(--reweight-group "${name:1:1}" --eps "$EPS") ;;
    g?_minus) extra=(--reweight-group "${name:1:1}" --eps "-$EPS") ;;
    *) echo "unknown run $name" >&2; exit 1 ;;
  esac
  run=("$PYTHON" -m experiments.maestro.run_shape --body "$BODY" --flow "$FLOW" --out "$dest/$name"
       ${extra[@]+"${extra[@]}"})
  state=0
  "${run[@]}" --check || state=$?
  case "$state" in
    0) echo "skip $name"; skipped=$((skipped + 1)); continue ;;
    3) ;;                                                      # not made yet
    4) if [[ "$FORCE" != 1 ]]; then
         echo "$dest/$name was computed from another sample, pretrained body or settings than requested now." \
              "Set FORCE=1 to make the runs again and replace the outputs." >&2
         exit 1
       fi ;;                                                   # a leftover in $OUT/fresh: made again
    *) exit "$state" ;;
  esac
  echo "$(date) start $name"
  "${run[@]}"
done
if [[ "$FORCE" == 1 ]]; then
  for name in "${runs[@]}"; do mv -f "$dest/$name.phi.npy" "$dest/$name.json" "$OUT/"; done
  rmdir "$dest" 2>/dev/null || true
  echo "${#runs[@]} runs replaced in $OUT."
elif [[ $skipped -gt 0 ]]; then
  echo "$skipped of ${#runs[@]} runs were skipped: their outputs in $OUT are those of this sample, pretrained body" \
       "and settings. FORCE=1 makes them again."
fi
