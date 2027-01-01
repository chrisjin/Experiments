#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python="${PYTHON:-/usr/bin/python3}"
mkdir -p reports
if ! "$python" -u sweep.py >> reports/sweep.log 2>&1; then
    printf '%s\n' 'Sweep exited with an error. Restarting from committed checkpoints once.' >> reports/sweep.log
    "$python" -u sweep.py >> reports/sweep.log 2>&1
fi
"$python" -u analyze.py > reports/analysis.log 2>&1
analysis_status=$?
if [ "$analysis_status" -eq 0 ]; then
    message="Record attention and MLP associative-memory results"
else
    message="Record available attention and MLP sweep checkpoints"
fi
git add -- . && git commit --only -m "$message" -- .
git_status=$?
if [ "$git_status" -ne 0 ]; then
    exit "$git_status"
fi
exit "$analysis_status"
