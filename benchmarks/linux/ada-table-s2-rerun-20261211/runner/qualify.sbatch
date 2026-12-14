#!/usr/bin/env bash
#SBATCH --job-name=fer-s2-qualify
#SBATCH --partition=ada
#SBATCH --account=immunology
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000M
#SBATCH --time=00:10:00
set -Eeuo pipefail
umask 077
[[ ${SLURM_JOB_PARTITION:-} == ada && ${SLURM_JOB_ACCOUNT:-} == immunology &&
   -z ${SLURM_JOB_GPUS:-} ]]
root=$(realpath -e -- "$1")
[[ "$root" == /scratch/firenze/NN/benchmarks/ada-table-s2-* ]]
out="$root/qualification"
mkdir "$out"
phase=receipt_check
finish() {
    local status=$?
    printf '%s\t%s\t%d\n' "$SLURM_JOB_ID" "$phase" "$status" > "$out/terminal.tsv.part"
    mv -T -- "$out/terminal.tsv.part" "$out/terminal.tsv"
}
trap finish EXIT
cd "$root/benchmark"
sha256sum --check --strict checksums.sha256 > "$out/controls.log"
for method in fastembedr_pca fastembedr_tsne fastembedr_umap fastembedr_umap_binary sklearn_pca; do
    passed=0
    for seed in 42 43 44; do
        case_dir="cases/COIL20__${method}__s${seed}"
        if [[ -s "$case_dir/layout-audit.json" &&
              "$(cat "$case_dir/terminal.tsv")" == $'pass\t0' &&
              "$(cat "$case_dir/exit-code")" == 0 ]]; then
            ((++passed))
        fi
    done
    printf '%s\t%s\n' "$method" "$passed" >> "$out/coil20-passes.tsv"
    (( passed >= 1 ))
done
phase=verified
