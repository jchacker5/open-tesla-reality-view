#!/bin/zsh
# One experiment run: retrain an existing work dir on its saved poses, then score it with otrv bench.
# Usage (from an otrv checkout): run_experiment.sh <work dir> <tag> <extra recon flags...>
#   e.g. run_experiment.sh work/lens_g_radial g05-radial --color-norm --steps 30000
# The log goes to work/ar-logs/<tag>.log. Used by every experiment in docs/EXPERIMENTS.md.
set -u
work=$1; tag=$2; shift 2
log=work/ar-logs/${tag}.log; mkdir -p work/ar-logs
start=$(date +%s)
uv run otrv recon $work --skip-sfm --eval "$@" > $log 2>&1 && uv run otrv bench $work --note "$tag: $*" >> $log 2>&1
rc=$?
echo "rc=$rc secs=$(( $(date +%s) - start ))" >> $log
tail -25 $log
