#!/usr/bin/env bash
#SBATCH --job-name=fer-coil-knn-check
#SBATCH --partition=ada
#SBATCH --account=immunology
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --constraint=large
#SBATCH --mem=64000M
#SBATCH --time=00:20:00
set -Eeuo pipefail
umask 077
export TZ=UTC LC_ALL=C
recipe=$(realpath -e -- "$1")
base=$(realpath -e -- "$2")
root=$(realpath -e -- "$3")
[[ "$recipe" == /scratch/firenze/NN/benchmarks/ada-coil-knn-* &&
   "$base" == /scratch/firenze/NN/benchmarks/ada-table-s2-* &&
   "$root" == /scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/comparator-inputs-a1/inputs/COIL20/workflow_comparators &&
   ${SLURM_JOB_PARTITION:-} == ada && ${SLURM_JOB_ACCOUNT:-} == immunology &&
   -z ${SLURM_JOB_GPUS:-} ]]
(cd "$recipe" && sha256sum --check --strict controls.sha256)
out="$recipe/job-$SLURM_JOB_ID"
mkdir "$out"
finish() {
    local status=$?
    printf '%s\t%d\n' "$SLURM_JOB_ID" "$status" > "$out/terminal.tsv.part"
    mv -T -- "$out/terminal.tsv.part" "$out/terminal.tsv"
}
trap finish EXIT
lscpu --json > "$out/hardware.json"
grep -Fq 'Intel(R) Xeon(R) Gold 6442Y' "$out/hardware.json"
runtime="$base/runtime-results/build-1753855"
[[ "$(cat "$runtime/terminal.tsv")" == $'1753855\tverified\t0' ]]
IFS=$'\t' read -r image_sha image recorded < "$runtime/image-identity.tsv"
actual=$(TZ=Africa/Johannesburg stat -Lc '%d:%i:%s:%y:%z' "$image")
[[ "${recorded#*:}" == "${actual#*:}" ]]
overlay="$runtime/runtime-overlay.img"
(cd "$runtime" && sha256sum --check --strict --quiet runtime.sha256)
awk -F '\t' '$1=="COIL20" && $2=="workflow_comparators/data_float32.bin" {print $3 "  data_float32.bin"}' \
    "$base/input-verification/input-fingerprints.tsv" > "$out/data.sha256"
(cd "$root" && sha256sum --check --strict "$out/data.sha256")
srun --exact --cpu-bind=cores bash "$recipe/pair.sh" "$recipe" "$image" "$overlay" "$root" "$out"
