#!/usr/bin/env bash
set -euo pipefail

prepare_only=false
if [[ $# == 2 && $1 == --prepare-only ]]; then
    prepare_only=true
    shift
fi
[[ $# == 1 ]]
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$run/../../.." && pwd -P)
ctl="$repo/benchmarks/linux/jss-memory-aware-20261124"
base="$run/.."
prior="$base/20261126-jss-ada-imagenet-terminal-a44"
plan="$base/20261125-jss-ada-comparator-figures-a8"
corrected="$base/20261125-jss-ada-comparator-corrected-retina-a15"
merge="$base/20261125-jss-ada-comparator-timeout-a17/merge-accounting.py"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

(cd "$run" && sha256sum -c --strict --quiet SHA256SUMS)
(cd "$prior" && sha256sum -c --strict --quiet SHA256SUMS)
bash "$prior/replay.sh" --prepare-only "$work/verified"
case=comparator-fits-2h-a2/cases/FlowRepository_FR-FCM-ZYRM_files__sklearn_tsne__s44
[[ ! -e "$work/verified/$case" ]]
tar -xzf "$run/capped-receipts.tar.gz" -C "$work/verified"
python3 -B "$merge" "$work/verified/slurm.tsv" "$run/capped-accounting.tsv" "$work/accounting.tsv"
if "$prepare_only"; then
    mv "$work/accounting.tsv" "$work/verified/slurm.tsv"
    mv "$work/verified" "$1"
    exit 0
fi
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl" \
    python3 -B "$ctl/report-ada-comparators.py" "$plan/plan.tsv" "$1" \
    --validated-attempts "$work/verified/validated-attempts.csv" \
    --slurm-accounting "$work/accounting.tsv" \
    --scheduler-repetition-policy "$plan/scheduler-repetition-policy.txt" \
    --corrected-attempts "$corrected/corrected-attempts.csv" --python-run comparator-fits-a2 \
    --manuscript --memory-limit-mib 64000 --fit-limit-seconds 7200 --separate-process-timeouts \
    --capped-retries "$work/verified/comparator-fits-2h-a1" \
    --capped-retries "$work/verified/comparator-fits-2h-a2" --require-complete
