#!/usr/bin/env bash
#SBATCH --account=immunology
#SBATCH --partition=ada
#SBATCH --qos=normal
#SBATCH --constraint=large
#SBATCH --hint=nomultithread
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000M
#SBATCH --time=00:25:00
#SBATCH --job-name=fer-usps-graph
set -euo pipefail
[[ ${SLURM_JOB_PARTITION:?} == ada && -z ${SLURM_JOB_GPUS:-} ]]
stage=$(pwd -P)
sha256sum -c --strict controls.sha256
input=/scratch/firenze/NN/Data/USPS/USPS_float32.RData
printf '%s  %s\n' "$(cat input.sha256)" "$input" | sha256sum -c --strict
image=/scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/release-image-main-e4c56cd-layer-a1
cmp source-lock.tsv "$image/source-lock.tsv"
read -r digest name < "$image/image.sha256"
[[ $name == resident-cuda.sif && $digest == "$(cut -f3 "$image/ada-image-verified.tsv")" ]]
[[ "$(stat -Lc $'%i\t%s\t%Y' "$image/$name")" == "$(cut -f4-6 "$image/ada-image-identity.tsv")" ]]
mkdir results
trap 'printf "%s\n" "$?" > "$stage/results/exit-code"' EXIT
lscpu > results/cpu.txt
cp source-lock.tsv input.sha256 "$image/"{image.sha256,ada-image-verified.tsv} results/
scontrol show job "$SLURM_JOB_ID" -o > results/slurm.txt
export APPTAINERENV_OMP_NUM_THREADS=2 APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_MKL_NUM_THREADS=1 APPTAINERENV_CUDA_VISIBLE_DEVICES=''
for seed in 0 41 42 43 44 45 46; do
    if ((seed == 0)); then
        modes=(prepare)
    elif ((seed % 2 == 0)); then
        modes=(fuzzy binary)
    else
        modes=(binary fuzzy)
    fi
    for mode in "${modes[@]}"; do
        printf '%s\t%s\n' "$seed" "$mode" >> results/order.tsv
        srun --exact --ntasks=1 --cpus-per-task=2 --cpu-bind=cores \
            apptainer exec --cleanenv --no-home --bind /scratch/firenze/NN:/scratch/firenze/NN \
            "$image/$name" /opt/r46/bin/Rscript --vanilla "$stage/fit.R" \
            "$mode" "$seed" "$input" "$stage/results" > "results/$mode-$seed.log" 2>&1
        if [[ $mode == prepare ]]; then
            (cd results && sha256sum neighbors.rds > neighbors.sha256)
        fi
    done
done
chmod -w results/neighbors.rds
printf '%s\n' "$SLURM_JOB_ID" > results/terminal
