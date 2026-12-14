#!/bin/bash
#SBATCH --account=immunology
#SBATCH --partition=ada
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --job-name=fer-s3-cuda-build
set -euo pipefail
umask 077
[[ $# == 3 && ${SLURM_JOB_ID:?} =~ ^[1-9][0-9]*$ &&
   ${SLURM_JOB_PARTITION:?} == ada && ${SLURM_JOB_ACCOUNT:?} == immunology &&
   ${SLURM_JOB_NUM_NODES:?} == 1 && ${SLURM_CPUS_PER_TASK:?} == 2 &&
   -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
controls=$(realpath -e -- "$1")
sources=$(realpath -e -- "$2")
destination=$(realpath -m -- "$3")
for path in "$controls" "$sources" "$destination"; do [[ "$path" == /scratch/firenze/NN/* ]]; done
[[ "$SLURM_JOB_PARTITION" == ada && "$SLURM_CPUS_PER_TASK" == 2 &&
   -z "${SLURM_JOB_GPUS:-}" && ! -e "$destination" ]]
(cd "$controls" && sha256sum --check --strict controls.sha256)
cmp -- "$controls/source-lock.tsv" "$sources/source-lock.tsv"
export FER_IMAGE_BASE_SHA256=91387e35888bdd61fbd75bff7add5cf4fca7b3b4bdc15522ab3eade78ea8ea2e
base=/scratch/firenze/NN/singularity/fastembedr_cuda.candidate_20261016_matrix.sif
srun --exact --ntasks=1 --cpus-per-task=2 --cpu-bind=cores bash \
    "$controls/cuda-build/build-local.sh" "$base" "$sources" "$destination"
srun --exact --ntasks=1 --cpus-per-task=2 --cpu-bind=cores bash \
    "$controls/cuda-build/verify-s3-runtime.sh" "$controls" "$destination"
