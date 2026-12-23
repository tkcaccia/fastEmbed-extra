#!/usr/bin/env bash
# One fit of each public cuML estimator after one cuVS KNN fit.
set -euo pipefail
umask 077
[[ $# == 2 && -d records && ! -e work ]]
source_fbin=$1
limit=$2
export FER_CARDS=1
[[ $limit =~ ^[1-9][0-9]*$ && $limit -le 7200 ]]
source ./prepare-worker.sh
rc=0
"$py" -Bu monitor.py --cards 1 --out records/monitor --timeout "$limit" -- \
    taskset --cpu-list "$cores" "$py" -IBu rapids.py work records || rc=$?
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader > records/final-contexts.txt
test ! -s records/final-contexts.txt
if [[ $rc != 0 ]]; then
    tail -c 2000 records/monitor/worker.log
    exit "$rc"
fi
test -s records/fit/complete.json
