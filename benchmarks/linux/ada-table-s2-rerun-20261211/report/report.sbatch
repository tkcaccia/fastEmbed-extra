#!/usr/bin/env bash
#SBATCH --job-name=fer-s2-report
#SBATCH --partition=ada
#SBATCH --account=immunology
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000M
#SBATCH --time=00:30:00
set -Eeuo pipefail
umask 077
export TZ=UTC LC_ALL=C
root=$(realpath -e -- "$1")
[[ "$root" == /scratch/firenze/NN/benchmarks/ada-table-s2-* &&
   ${SLURM_JOB_PARTITION:-} == ada && ${SLURM_JOB_ACCOUNT:-} == immunology &&
   -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
recipe="$root/report-recipe"
mkdir -p "$root/reports"
out="$root/reports/slurm-$SLURM_JOB_ID"
mkdir "$out"
finish() {
    local status=$?
    printf '%s\t%d\n' "$SLURM_JOB_ID" "$status" > "$out/terminal.tsv.part"
    mv -T -- "$out/terminal.tsv.part" "$out/terminal.tsv"
}
trap finish EXIT
(cd "$recipe" && sha256sum --check --strict controls.sha256) > "$out/report-controls.log"
(cd "$root/benchmark" && sha256sum --check --strict checksums.sha256) > "$out/case-controls.log"
jobs=$(awk -F '\t' 'NR>1 {print $2}' "$root/submission.tsv" | paste -sd, -)
[[ "$jobs" =~ ^[0-9]+(,[0-9]+)+$ ]]
sacct --parsable2 --jobs "$jobs" \
    --format=JobID%32,JobIDRaw,State%40,ElapsedRaw,ReqMem,AllocCPUS,NodeList,ExitCode,MaxRSS \
    > "$out/scheduler.tsv"
srun --exact --cpu-bind=cores python3 -B "$recipe/collect-s2.py" "$root" "$out"
(cd "$out" && sha256sum scheduler.tsv attempts.csv completion-audit.csv method-cells.csv \
    completion-summary.json comparison/*.csv > results.sha256)
