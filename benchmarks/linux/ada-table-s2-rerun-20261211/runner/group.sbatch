#!/usr/bin/env bash
#SBATCH --job-name=fer-table-s2
#SBATCH --account=immunology
#SBATCH --partition=ada
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --constraint=large
#SBATCH --cpus-per-task=4
#SBATCH --mem=64000M
#SBATCH --time=09:30:00
#SBATCH --signal=B:TERM@60
set -Eeuo pipefail
umask 077
export LC_ALL=C TZ=UTC PYTHONDONTWRITEBYTECODE=1
root=$(realpath -e -- "$1")
runtime=$(realpath -e -- "$2")
inputs=$(realpath -e -- "$3")
benchmark=$(realpath -e -- "$root/benchmark")
position=${SLURM_ARRAY_TASK_ID:?}
[[ "$root" == /scratch/firenze/NN/benchmarks/ada-table-s2-* &&
   "$runtime" == /scratch/firenze/NN/benchmarks/ada-table-s2-*/runtime-results/build-* &&
   "$inputs" == /scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/comparator-inputs-a1 &&
   "$SLURM_JOB_PARTITION" == ada && "$SLURM_JOB_ACCOUNT" == immunology &&
   "$SLURM_JOB_NUM_NODES" == 1 && "$SLURM_CPUS_PER_TASK" == 4 &&
   "${SLURM_MEM_PER_NODE:?}" == 64000 && -z ${SLURM_JOB_GPUS:-} &&
   "$position" =~ ^[0-9]+$ && "$position" -lt 154 ]]
cd "$benchmark"
sha256sum -c --strict checksums.sha256
IFS=$'\t' read -r dataset language method < <(sed -n "$((position + 1))p" groups.tsv)
[[ "$dataset" =~ ^[[:alnum:]_-]+$ && "$method" =~ ^[[:alnum:]_-]+$ ]]
case "$language" in r|python) ;; *) exit 2 ;; esac
group="$benchmark/group-results/$position"
mkdir -- "$group"
scratch=
phase=admission
finish() {
    local code=$?
    trap - EXIT
    if [[ "$scratch" == /tmp/fer-s2-"${SLURM_JOB_ID}".* ]]; then
        rm -rf -- "$scratch"
    fi
    printf '%s\t%s\t%s\t%s\n' "$SLURM_JOB_ID" "$position" "$phase" "$code" \
        > "$group/terminal.tsv.part"
    mv -T -- "$group/terminal.tsv.part" "$group/terminal.tsv"
    exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
same_nfs_file() {
    local recorded=$1 observed
    observed=$(TZ="$2" stat -Lc '%d:%i:%s:%y:%z' -- "$3")
    if [[ "${recorded#*:}" != "${observed#*:}" ]]; then
        printf 'Shared file differs: %s
Expected: %s
Observed: %s
'             "$3" "$recorded" "$observed" >&2
        return 1
    fi
    if [[ "${recorded%%:*}" != "${observed%%:*}" ]]; then
        printf 'Same shared file across different node-local mount IDs: %s (%s, %s)
'             "$3" "${recorded%%:*}" "${observed%%:*}"
    fi
}
phase=runtime_qualification
grep -Eq $'^[0-9]+\tverified\t0$' "$runtime/terminal.tsv"
cmp -- source-lock.tsv "$runtime/source-lock.tsv"
IFS=$'\t' read -r image_sha image stamp < "$runtime/image-identity.tsv"
[[ "$image_sha" == 9a2e2272f38e62267c8d862c0e7a4ea78c232076d534ab7842fe1ccb8af043cc &&
   "$image" == /scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/image-a3/resident-cuda.sif ]]
same_nfs_file "$stamp" Africa/Johannesburg "$image"
phase=overlay_qualification
overlay="$runtime/runtime-overlay.img"
[[ -s "$overlay" && "$(stat -Lc '%a' -- "$overlay")" == 444 ]]
IFS=$'\t' read -r overlay_hash overlay_stamp < "$benchmark/runtime-binding.tsv"
[[ "$overlay_hash" =~ ^[a-f0-9]{64}$ &&
   "$overlay_hash" == "$(awk '$2=="runtime-overlay.img" {print $1}' "$runtime/runtime.sha256")" ]]
same_nfs_file "$overlay_stamp" UTC "$overlay"
phase=cpu_model
cp -- "$runtime/"{image-identity.tsv,source-lock.tsv,runtime.sha256} "$group/"
printf '%s  resident-cuda.sif\n' "$image_sha" > "$group/image.sha256"
lscpu --json > "$group/hardware.json"
grep -q 'Intel(R) Xeon(R) Gold 6442Y' "$group/hardware.json"

phase=input_qualification
verification="$root/input-verification"
grep -Eq $'^[0-9]+\tverified\t0$' "$verification/terminal.tsv"
(cd "$verification" && sha256sum -c --strict input-fingerprints.sha256)
source="$inputs/inputs/$dataset"
workflows="$source/workflow_comparators"
manifest="$workflows/manifest.csv"
cmp -- "$manifest" "$inputs/cases/$dataset/manifest.csv"
cp -- "$manifest" "$group/input.csv"
for rel in matched_inputs.rds workflow_comparators/{manifest.csv,data_float32.bin,rows_labels.csv,quality_compact_affinity.csv}; do
    IFS=$'\t' read -r item path digest stamp < <(
        awk -F '\t' -v d="$dataset" -v p="$rel" '$1==d && $2==p {print; n++} END {exit n!=1}' \
            "$verification/input-fingerprints.tsv"
    )
    [[ "$item" == "$dataset" && "$path" == "$rel" && "$digest" =~ ^[a-f0-9]{64}$ ]]
    same_nfs_file "$stamp" UTC "$source/$path"
    case "$rel" in
        matched_inputs.rds|workflow_comparators/quality_compact_affinity.csv)
            printf '%s  %s\n' "$digest" "$rel" >> "$group/quality-inputs.sha256" ;;
        workflow_comparators/data_float32.bin|workflow_comparators/rows_labels.csv)
            printf '%s  %s\n' "$digest" "${rel##*/}" >> "$group/data.sha256" ;;
    esac
done

phase=local_workspace
scratch=$(mktemp -d "/tmp/fer-s2-${SLURM_JOB_ID}.XXXXXXXX")
[[ $(df -Pk "$scratch" | awk 'NR==2{print $4}') -ge 2097152 ]]
runtime_tool=$(command -v apptainer || command -v singularity)
export APPTAINERENV_CUDA_VISIBLE_DEVICES='' APPTAINERENV_TZ=UTC
export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4
export APPTAINERENV_MKL_NUM_THREADS=4 APPTAINERENV_NUMBA_NUM_THREADS=4
export APPTAINERENV_R_LIBS=/opt/fer-ada-latest/library:/opt/cagra-library
export APPTAINERENV_R_LIBS_USER=/opt/fer-ada-latest/library
export APPTAINERENV_R_ENVIRON_USER=/dev/null APPTAINERENV_R_PROFILE_USER=/dev/null
command_base=("$runtime_tool" exec --cleanenv --no-home --overlay "$overlay:ro"
    --bind "$benchmark:$benchmark:ro" --bind "$inputs:$inputs:ro"
    --bind "$scratch:$scratch:rw" "$image")

run_seed() (
    local seed=$1 case_id="${dataset}__${method}__s${1}"
    local work="$scratch/$case_id" final="$benchmark/cases/$case_id"
    local result code=0 outcome=failed
    [[ ! -e "$final" ]]
    mkdir -- "$work" "$work/tmp" "$work/tmp/numba"
    cp -- "$group/"{source-lock.tsv,image.sha256,input.csv,quality-inputs.sha256,data.sha256,hardware.json} "$work/"
    printf 'fit_limit_s\tmemory_limit_mib\n7200\t64000\n' > "$work/resource-budget.tsv"
    case_receipt() {
        local job=$1
        printf 'dataset\trunner\tmethod\tseed\tworkers\ttimeout_s\tslurm_job\n%s\t%s\t%s\t%s\t4\t7200\t%s\n' \
            "$dataset" "$language" "$method" "$seed" "$job" > "$work/case.tsv"
    }
    publish() {
        local stage="$benchmark/cases/.$case_id.partial-$SLURM_JOB_ID"
        local file
        mkdir -- "$stage"
        for file in case.tsv terminal.tsv exit-code resource-budget.tsv input.csv source-lock.tsv \
            image.sha256 quality-inputs.sha256 data.sha256 hardware.json command-argv.txt \
            slurm-step-id physical-cores.txt cpu-mask fit.started fit.finished fit-budget.json \
            layout-audit.json layout-audit.log process.time.txt process.exit.txt replication-policy.json; do
            if [[ -f "$work/$file" ]]; then cp -- "$work/$file" "$stage/"; fi
        done
        if [[ -f "$work/worker.log" ]]; then
            tail -c 262144 "$work/worker.log" > "$stage/worker.log"
        fi
        if [[ -n "${result:-}" && -d "$result" ]]; then
            local relative=${result#"$work/"}
            mkdir -p -- "$stage/$relative"
            for file in result.csv status.csv timing_repetitions.csv quality_layout.csv; do
                if [[ -f "$result/$file" ]]; then cp -- "$result/$file" "$stage/$relative/"; fi
            done
        fi
        mv -T -- "$stage" "$final"
        rm -rf -- "$work"
    }
    case_receipt "$SLURM_JOB_ID"
    if [[ "$seed" != 42 ]]; then
        python3 -B "$benchmark/check-ada-comparator-repetition.py" "$benchmark" "$work"
        if [[ -s "$work/replication-policy.json" ]]; then
            printf 'not_run_replication_policy\t0\n' > "$work/terminal.tsv"
            printf '0\n' > "$work/exit-code"
            publish
            exit 0
        fi
    fi
    export APPTAINERENV_TMPDIR="$work/tmp" APPTAINERENV_NUMBA_CACHE_DIR="$work/tmp/numba"
    export APPTAINERENV_FASTEMBEDR_FIT_WINDOW="$work"
    local options=(--dataset="$dataset" --method="$method" --backend=cpu --threads=4
        --seed="$seed" --n-components=2 --timing-reps=1 --timeout-seconds=7200)
    local command
    if [[ "$language" == r ]]; then
        command=("${command_base[@]}" /opt/r46/bin/Rscript --vanilla "$benchmark/common/run_r_comparator.R"
            "${options[@]}" --independent-fit=TRUE --full-dataset=TRUE
            "--input-root=$inputs/inputs" "--output-root=$work")
        result="$work/workflow_comparators/r_cpu/$dataset/$method"
    else
        command=("${command_base[@]}" /opt/conda/bin/python "$benchmark/common/run_python_comparator.py"
            "${options[@]}" --independent-fit "--input-dir=$workflows" "--output-dir=$work/results")
        result="$work/results"
    fi
    printf '%s\n' "${command[@]}" > "$work/command-argv.txt"
    srun --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --cpu-bind=cores \
        bash "$benchmark/step.sh" "$work" \
        python3 -B "$benchmark/time-ada-comparator-fit.py" "$work" 7200 1200 \
        bash "$benchmark/common/run_measured.sh" cpu "$work/process" -- "${command[@]}" \
        > "$work/worker.log" 2>&1 || code=$?
    if [[ -s "$work/slurm-step-id" ]]; then case_receipt "$(cat "$work/slurm-step-id")"; fi
    if [[ "$code" == 0 ]]; then
        timeout --signal=TERM --kill-after=15s 1200 \
            python3 -B "$benchmark/check-result.py" "$work" "$result" \
                "$workflows/rows_labels.csv" >> "$work/worker.log" 2>&1 || code=$?
        if [[ "$code" == 0 ]]; then outcome=pass; fi
    elif [[ "$code" == 124 && -s "$work/fit-budget.json" ]]; then
        outcome=timeout
    elif [[ "$code" == 137 ]]; then
        outcome=killed_unclassified
    fi
    printf '%s\t%s\n' "$outcome" "$code" > "$work/terminal.tsv"
    printf '%s\n' "$code" > "$work/exit-code"
    publish
)

for seed in 42 43 44; do
    phase="seed$seed"
    run_seed "$seed"
done
phase=finished
