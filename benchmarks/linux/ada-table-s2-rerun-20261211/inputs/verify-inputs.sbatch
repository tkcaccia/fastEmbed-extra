#!/usr/bin/env bash
#SBATCH --job-name=fer-s2-inputs
#SBATCH --partition=ada
#SBATCH --account=immunology
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000M
#SBATCH --time=00:25:00

set -Eeuo pipefail
umask 077
export TZ=UTC LC_ALL=C
campaign=$(realpath -e -- "$1")
historical=$(realpath -e -- "$2")
[[ "$campaign" == /scratch/firenze/NN/benchmarks/ada-table-s2-* &&
   "$historical" == /scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/comparator-inputs-a1 &&
   ${SLURM_JOB_PARTITION:-} == ada && ${SLURM_JOB_ACCOUNT:-} == immunology &&
   -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
recipe="$campaign/input-recipe"
out="$campaign/input-verification"
mkdir "$out"
phase=admission
finish() {
    local status=$?
    printf '%s\t%s\t%d\n' "$SLURM_JOB_ID" "$phase" "$status" > "$out/terminal.tsv.part"
    mv -T -- "$out/terminal.tsv.part" "$out/terminal.tsv"
}
trap finish EXIT
(cd "$recipe" && sha256sum --check --strict controls.sha256) > "$out/controls.log"
phase=input_checks
srun --exact --cpu-bind=cores python3 -B "$recipe/verify-inputs.py" "$recipe" "$historical" "$out"
(cd "$out" && sha256sum input-fingerprints.tsv > input-fingerprints.sha256)
phase=verified
