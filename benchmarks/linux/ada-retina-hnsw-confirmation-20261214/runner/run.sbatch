#!/usr/bin/env bash
#SBATCH --job-name=fer-retina-embedding
#SBATCH --account=immunology
#SBATCH --partition=ada
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --constraint=large
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --signal=B:TERM@45
set -Eeuo pipefail
umask 077
export LC_ALL=C TZ=UTC PYTHONDONTWRITEBYTECODE=1
[[ $# == 1 && ${SLURM_JOB_PARTITION:?} == ada && ${SLURM_JOB_ACCOUNT:?} == immunology &&
   ${SLURM_JOB_NUM_NODES:?} == 1 && ${SLURM_CPUS_PER_TASK:?} == 4 &&
   ${SLURM_MEM_PER_NODE:?} == 8192 && -z ${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-} ]]
capsule=$(realpath -e -- "$1")
[[ "$capsule" == /scratch/firenze/NN/benchmarks/* ]]
(cd "$capsule"; sha256sum --strict -c SHA256SUMS)
out="$capsule/job-${SLURM_JOB_ID:?}"
mkdir -- "$out"
phase=admission
finish() {
    local code=$?
    trap - EXIT
    printf '%s\t%s\t%s\n' "$SLURM_JOB_ID" "$phase" "$code" > "$out/terminal.tsv.part"
    mv -T -- "$out/terminal.tsv.part" "$out/terminal.tsv"
    exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
scontrol show job "$SLURM_JOB_ID" -o > "$out/slurm.txt"
phase=paired_public_fits
srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --cpu-bind=cores \
    bash "$capsule/run-pair.sh" "$capsule" "$out" > "$out/worker.log" 2>&1
phase=verified_paired_public_fits
