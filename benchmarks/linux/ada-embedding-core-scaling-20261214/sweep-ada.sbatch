#!/usr/bin/env bash
#SBATCH --account=immunology
#SBATCH --partition=ada
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --constraint=large
#SBATCH --array=0-5%1
#SBATCH --job-name=fer-ada-embeddings
set -Eeuo pipefail
umask 077
export LC_ALL=C TZ=UTC
[[ $# == 4 && ${SLURM_JOB_PARTITION:?} == ada &&
   ${SLURM_JOB_ACCOUNT:?} == immunology && ${SLURM_JOB_NUM_NODES:?} == 1 &&
   -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
controls=$(realpath -e -- "$1")
runtime=$(realpath -e -- "$2")
dataset=$3
workers=$4
case "$workers" in 1|2|4|8|12|16|24|32|40) ;; *) exit 2 ;; esac
base=$(pwd -P)
[[ "$controls" == /scratch/firenze/NN/* && "$runtime" == /scratch/firenze/NN/* &&
   "$base" == /scratch/firenze/NN/*/"$dataset/core-$workers" &&
   "$dataset" =~ ^[[:alnum:]_-]+$ ]]
(cd "$controls" && sha256sum --strict -c controls.sha256)
case_row=$(awk -F '\t' -v dataset="$dataset" -v workers="$workers" '
    $1 == dataset && $2 == workers { print; found++ }
    END { exit found != 1 }' "$controls/cases.tsv")
IFS=$'\t' read -r _ _ allocation _ _ <<<"$case_row"
[[ ${SLURM_CPUS_PER_TASK:?} == "$allocation" ]]
# The NFS device number is node-local; inode, size, mtime and ctime identify
# the same shared payload across the build, submit and compute nodes.
same_nfs_file() {
    local recorded=$1 observed
    observed=$(TZ="$2" stat -Lc '%d:%i:%s:%y:%z' -- "$3")
    [[ "${recorded#*:}" == "${observed#*:}" ]]
}

grep -Eq $'^[0-9]+\tverified\t0$' "$runtime/terminal.tsv"
cmp -- "$base/../../source-lock.tsv" "$runtime/source-lock.tsv"
IFS=$'\t' read -r image_sha image image_stamp < "$runtime/image-identity.tsv"
IFS=$'\t' read -r overlay_sha overlay_stamp < "$base/../../runtime-binding.tsv"
[[ "$image_sha" =~ ^[a-f0-9]{64}$ && "$overlay_sha" =~ ^[a-f0-9]{64}$ &&
   "$image" == /scratch/firenze/NN/* &&
   -s "$runtime/runtime-overlay.img" &&
   "$(stat -Lc '%a' -- "$runtime/runtime-overlay.img")" == 444 ]]
same_nfs_file "$image_stamp" Africa/Johannesburg "$image"
same_nfs_file "$overlay_stamp" UTC "$runtime/runtime-overlay.img"
awk -v hash="$overlay_sha" '$1 == hash && $2 == "runtime-overlay.img" { found++ }
    END { exit found != 1 }' "$runtime/runtime.sha256"

row=$(awk -F '\t' -v key="$dataset" '$1 == key { print; found++ }
    END { exit found != 1 }' "$controls/inputs.tsv")
IFS=$'\t' read -r name display rows features input digest graph graph_digest graph_bytes knn_digest <<<"$row"
[[ "$name" == "$dataset" && "$input" == /scratch/firenze/NN/* &&
   "$graph" == /scratch/firenze/NN/* && "$rows" =~ ^[1-9][0-9]*$ &&
   "$features" =~ ^[1-9][0-9]*$ && "$graph_bytes" =~ ^[1-9][0-9]*$ &&
   "$digest" =~ ^[a-f0-9]{64}$ && "$graph_digest" =~ ^[a-f0-9]{64}$ &&
   "$knn_digest" =~ ^[a-f0-9]{64}$ ]]
task=${SLURM_ARRAY_TASK_ID:?}
[[ "$task" =~ ^[0-5]$ ]]
if [[ "$task" -lt 3 ]]; then method=tsne; else method=umap; fi
seed=$((42 + task % 3))
out="$base/$method-seed$seed"
mkdir -- "$out" "$out/tmp"
trap 'printf "%s\n" "$?" > "$out/exit-code"' EXIT

if [[ "$seed" != 42 && -s "$base/$method-seed42/embedding.terminal" ]]; then
    [[ $(cat "$base/$method-seed42/exit-code") == 0 ]]
    python3 - "$base/$method-seed42" "$out" <<'PY'
import json
import math
from pathlib import Path
import sys

first, output = map(Path, sys.argv[1:])
result = json.loads((first / "result.json").read_text())
seconds = result["full_embedding_seconds"]
if result["status"] == "pass" and math.isfinite(seconds) and seconds > 3600:
    receipt = dict(status="not_run_replication_policy", baseline_case=first.name,
                   baseline_call_seconds=seconds, cutoff_seconds=3600,
                   worker_started=False)
    (output / "replication-policy.json").write_text(json.dumps(receipt) + "\n")
PY
    if [[ -s "$out/replication-policy.json" ]]; then
        cat "$out/replication-policy.json"
        exit 0
    fi
fi

# Verify payloads on Ada compute, outside the fit timer.
[[ "$(stat -Lc '%s' -- "$input")" == "$((4 * rows * features))" &&
   "$(stat -Lc '%s' -- "$graph/knn.rds")" == "$graph_bytes" ]]
printf '%s  %s\n' "$digest" "$input" | sha256sum --strict -c
printf '%s  %s\n' "$graph_digest" "$graph/SHA256SUMS" | sha256sum --strict -c
awk -v hash="$knn_digest" '$1 == hash && $2 == "knn.rds" { found++ }
    END { exit found != 1 }' "$graph/SHA256SUMS"
(cd "$graph" && sha256sum --strict -c SHA256SUMS)
mkdir "$out/graph"
ln -s -- "$graph/knn.rds" "$out/graph/knn.rds"
cp -- "$graph/"{knn-audit.json,source-lock.tsv,SHA256SUMS} "$out/graph/"
cp -- "$runtime/"{source-lock.tsv,image-identity.tsv} "$out/"
cp -- "$base/../../runtime-binding.tsv" "$out/runtime-binding.tsv"
printf '%s  %s\n' "$image_sha" "$(basename -- "$image")" > "$out/image.sha256"
printf '%s\t%s\t%s\t%s\n' "$dataset" "$rows" "$features" "$digest" > "$out/input.tsv"
lscpu --json > "$out/hardware.json"
scontrol show job "$SLURM_JOB_ID" -o > "$out/slurm.txt"
srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$workers" --cpu-bind=cores \
    bash "$controls/sweep-ada-step.sh" "$runtime" "$image" "$out" "$controls" \
         "$input" "$method" "$seed" "$workers" > "$out/worker.log" 2>&1
[[ -s "$out/result.json" ]]
printf '%s\n' "${SLURM_JOB_ID:?}" > "$out/embedding.terminal"
