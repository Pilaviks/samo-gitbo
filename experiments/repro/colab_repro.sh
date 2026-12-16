#!/usr/bin/env bash
# Reproduction check on Colab: the original GIT-BO (rosenyu304/GITBO @ b840861) and ours, Ackley D = 100,
# seeds 0-4, code defaults (50 initial points, 200 iterations), --device cuda. Run from /content/gitbo-safe.
# Ours resumes from its .npz checkpoint; the original saves only at the end and starts over if interrupted.
set -u
export OUT="${OUT:-/content/drive/MyDrive/samo-gitbo/colab_run/repro}"
export CLONE="${CLONE:-/content/GITBO}"
export OURS_PY="${OURS_PY:-/content/gitbo-safe/.venv/bin/python}"
export THEIRS_PY="${THEIRS_PY:-/content/venv_gitbo/bin/python}"
mkdir -p "$OUT/logs"

run_one() {  # IMPL SEED
  local impl=$1 s=$2 rc
  local log="$OUT/logs/${impl}__ackley__D100__seed${s}.log"
  if [ "$impl" = ours ]; then
    "$OURS_PY" experiments/repro/run_ours.py --dim 100 --seed "$s" --device cuda --out "$OUT" > "$log" 2>&1
  else
    "$THEIRS_PY" experiments/repro/run_original.py --clone "$CLONE" --dim 100 --seed "$s" --device cuda --out "$OUT" > "$log" 2>&1
  fi
  rc=$?
  echo "$(date +%H:%M:%S) $impl seed $s exit $rc"
}
export -f run_one

for s in 0 1 2 3 4; do echo "original $s"; echo "ours $s"; done | xargs -P "${P:-4}" -L 1 bash -c 'run_one "$@"' _
