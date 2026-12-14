#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# == 2 && -z ${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-} ]]
capsule=$1; out=$2
root=/scratch/firenze/NN/benchmarks
benchmark="$root/ada-table-s2-bundled-20261214-a3/benchmark"
a2="$root/ada-table-s2-bundled-20261214-a2"
runtime="$a2/runtime-results/build-1758195"
verification="$a2/input-verification"
input="$a2/comparator-inputs"
candidate="$root/ada-retina-hnsw-factorial-candidate-20261214-a1"
predecessor="$candidate/job-1758504"
dataset=Macosko2015_retina
dataset_inputs="$input/inputs/$dataset"
workflows="$dataset_inputs/workflow_comparators"
oracle="$benchmark/common/retina-independent-reference.rds"
overlay="$runtime/runtime-overlay.img"
lscpu --json > "$out/hardware.json"
grep -q 'Intel(R) Xeon(R) Gold 6442Y' "$out/hardware.json"

# Verify old compute-produced identities before opening any model.
[[ $(cat "$runtime/terminal.tsv") == $'1758195\tverified\t0' &&
   $(cat "$verification/terminal.tsv") == $'1758197\tverified\t0' &&
   $(cat "$predecessor/terminal.tsv") == $'1758504\tverified_retina_adaptive_comparison\t0' &&
   $(stat -Lc '%a:%s' "$overlay") == 444:402653184 ]]
cmp "$runtime/source-lock.tsv" "$benchmark/source-lock.tsv"
IFS=$'\t' read -r image_sha image stamp < "$runtime/image-identity.tsv"
[[ "$image" == /scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/release-image-main-e75f331-layer-a1/resident-cuda.sif &&
   "$image_sha" == 15b600745f2ed6faba08ac0ade385ba718c54c4480e99d8bc2eefb75e2eade50 ]]
observed=$(TZ=Africa/Johannesburg stat -Lc '%d:%i:%s:%y:%z' "$image")
[[ "${stamp#*:}" == "${observed#*:}" ]]
printf '%s  %s\n' \
    489c07c3dc6534a84bbe315efe63199bb283315e5661f5701cbf1e00aecce4a0 "$overlay" \
    3b87dcaee0a3e003c2ba0a9a7c5bd420c3d2dbefecc8e3b0607014713edf079f "$benchmark/checksums.sha256" \
    7c4244d985ff2b97d32f66b33719257baa279238d89b6ed23424517d714dd228 "$candidate/CANDIDATE.sha256" \
    6c99f79c76f617f81ce5f41d76e19013096724e0542bdd2c4ef1e17bc7f2f5be "$predecessor/adaptive-comparison.json" \
    > "$out/controls.sha256"
sha256sum --strict -c "$out/controls.sha256" > "$out/controls-check.log"
cmp -- "$capsule/a3-deployed-checksums.sha256" "$benchmark/checksums.sha256"
(cd "$benchmark"; sha256sum --strict -c checksums.sha256) >> "$out/controls-check.log"
(cd "$candidate"; sha256sum --strict -c CANDIDATE.sha256) >> "$out/controls-check.log"
(cd "$verification"; sha256sum --strict -c input-fingerprints.sha256) >> "$out/controls-check.log"
grep -Fqx aac6cbeabaae71bd76305e07188645826a3b184d "$candidate/faissR.commit"
python3 -B "$capsule/compare.py" prerequisite "$predecessor/adaptive-comparison.json"
cp -p "$candidate/faissR.commit" "$out/candidate-faissR.commit"
cp -p "$benchmark/source-lock.tsv" "$out/stock-source-lock.tsv"
cp -p "$runtime/image-identity.tsv" "$out/"
cp -p "$predecessor/adaptive-comparison.json" "$out/prerequisite-knn.json"

cmp "$workflows/manifest.csv" "$input/cases/$dataset/manifest.csv"
for rel in matched_inputs.rds workflow_comparators/{manifest.csv,data_float32.bin,rows_labels.csv,quality_compact_affinity.csv}; do
    digest=$(awk -F '\t' -v d="$dataset" -v p="$rel" '$1==d && $2==p {print $3; n++} END {exit n!=1}' \
        "$verification/input-fingerprints.tsv")
    [[ "$digest" =~ ^[a-f0-9]{64}$ ]]
    printf '%s  %s\n' "$digest" "$dataset_inputs/$rel" >> "$out/input-files.sha256"
    case "$rel" in
        matched_inputs.rds|workflow_comparators/quality_compact_affinity.csv)
            printf '%s  %s\n' "$digest" "$rel" >> "$out/quality-inputs.sha256" ;;
        workflow_comparators/data_float32.bin|workflow_comparators/rows_labels.csv)
            printf '%s  %s\n' "$digest" "${rel##*/}" >> "$out/data.sha256" ;;
    esac
done
printf '%s  %s\n' 75df246bcefd8ebd1a1584e6f4e624a941a6be28d2fffbc381dcca8991d4b229 "$oracle" >> "$out/input-files.sha256"
grep -Fqx '0947f2f999e286dbbe90b9b7a82946b79ee23566652a34e1aa0406bae22843ac  data_float32.bin' "$out/data.sha256"
grep -Fqx '688a51426212f8b12068943307af9597ff31a2488869730edc4557557cd288a7  matched_inputs.rds' "$out/quality-inputs.sha256"
grep -Fqx '9ba4fbe5d925a9b95b268e8da0fd8cc7b5a38727aa7a9e0062ff507eb1d26607  workflow_comparators/quality_compact_affinity.csv' "$out/quality-inputs.sha256"
sha256sum --strict -c "$out/input-files.sha256" > "$out/input-check.log"

scratch=$(mktemp -d "/tmp/fer-retina-full-${SLURM_JOB_ID}.XXXXXXXX")
[[ "$scratch" == /tmp/fer-retina-full-"${SLURM_JOB_ID}".* ]]
trap 'rm -rf -- "$scratch"' EXIT
[[ $(df -Pk "$scratch" | awk 'NR==2{print $4}') -ge 2097152 ]]
launcher=$(command -v apptainer || command -v singularity)
export APPTAINERENV_CUDA_VISIBLE_DEVICES='' APPTAINERENV_TZ=UTC
export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4
export APPTAINERENV_MKL_NUM_THREADS=4
common=("$launcher" exec --cleanenv --no-home --overlay "$overlay:ro"
        --bind "$benchmark:$benchmark:ro" --bind "$input:$input:ro"
        --bind "$capsule:$capsule:ro" --bind "$out:$out:rw" --bind "$scratch:$scratch:rw")
"${common[@]}" --bind "$candidate:$candidate:ro" --pwd "$scratch" "$image" \
    /bin/bash "$capsule/build-candidate.sh" "$benchmark" "$candidate" "$scratch" "$out"
candidate_dll="$scratch/library/faissR/libs/faissR.so"
sha256sum "$candidate_dll" > "$out/candidate-local-native.sha256"
candidate_bind=(--bind "$scratch/library/faissR:/opt/fer-ada-latest/library/faissR:ro")
for arm in stock candidate; do
    bind=()
    if [[ "$arm" == candidate ]]; then bind=("${candidate_bind[@]}"); fi
    "${common[@]}" "${bind[@]}" --pwd "$scratch" "$image" /bin/bash "$benchmark/run-pinned-r.sh" \
        "$capsule/probe.R" "$arm" > "$out/$arm-namespace.tsv"
done
python3 -B "$capsule/compare.py" namespace "$out"

run_arm() (
    local method=$1 seed=$2 arm=$3
    local name="$method-seed$seed-$arm"
    local work="$scratch/$name" saved="$out/$name"
    local result="$work/workflow_comparators/r_cpu/$dataset/$method"
    local code=0 state=failed
    mkdir -- "$work" "$work/tmp" "$saved"
    cp "$out/"{data.sha256,quality-inputs.sha256} "$work/"
    cp "$workflows/manifest.csv" "$work/input.csv"
    printf 'dataset\trunner\tmethod\tseed\tworkers\ttimeout_s\tslurm_job\n%s\tr\t%s\t%s\t4\t180\t%s.%s\n' \
        "$dataset" "$method" "$seed" "$SLURM_JOB_ID" "$SLURM_STEP_ID" > "$work/case.tsv"
    local bind=()
    if [[ "$arm" == candidate ]]; then bind=("${candidate_bind[@]}"); fi
    export APPTAINERENV_TMPDIR="$work/tmp" APPTAINERENV_FASTEMBEDR_FIT_WINDOW="$work"
    export APPTAINERENV_FER_RETINA_RECALL_REFERENCE="$oracle" APPTAINERENV_FER_RETINA_RECALL_OUTPUT="$work/knn-audit.json"
    local command=("${common[@]}" "${bind[@]}" --pwd "$scratch" "$image"
        /bin/bash "$benchmark/run-pinned-r.sh" "$benchmark/common/run-retina-hnsw-comparator.R"
        --dataset="$dataset" --method="$method" --backend=cpu --threads=4 --seed="$seed" --n-components=2
        --timing-reps=1 --timeout-seconds=180 --independent-fit=TRUE --full-dataset=TRUE
        --input-root="$input/inputs" --output-root="$work")
    printf '%s\n' "${command[@]}" > "$work/command-argv.txt"
    bash "$benchmark/step.sh" "$work" python3 -B "$benchmark/time-ada-comparator-fit.py" "$work" 180 60 \
        bash "$benchmark/common/run_measured.sh" cpu "$work/process" -- "${command[@]}" \
        > "$saved/worker.log" 2>&1 || code=$?
    if [[ "$code" == 0 ]]; then
        timeout -s TERM -k 5s 30s python3 -B "$benchmark/check-result.py" "$work" "$result" "$workflows/rows_labels.csv" \
            >> "$saved/worker.log" 2>&1 || code=$?
        if [[ "$code" == 0 ]]; then state=audited; fi
    fi
    for file in "$work"/{case.tsv,data.sha256,quality-inputs.sha256,input.csv,command-argv.txt,physical-cores.txt,cpu-mask,slurm-step-id,fit-budget.json,process.time.txt,process.exit_status,knn-audit.json,knn-audit.json.csv,layout-audit.json} \
        "$result"/{result.csv,status.csv,timing_repetitions.csv,quality_layout.csv}; do
        if [[ -f "$file" ]]; then cp -- "$file" "$saved/"; fi
    done
    printf '%s\t%s\t%s\t%s\t%s\n' "$method" "$seed" "$arm" "$state" "$code" > "$saved/terminal.tsv"
    printf '%s %s %s %s %s\n' "$method" "$seed" "$arm" "$state" "$code"
    [[ "$code" == 0 ]]
)
failed=0
while IFS=$'\t' read -r method seed first second; do
    [[ "$method" == method ]] && continue
    run_arm "$method" "$seed" "$first" || failed=1
    run_arm "$method" "$seed" "$second" || failed=1
done < "$capsule/plan.tsv"
sha256sum --strict -c "$out/input-files.sha256" > "$out/input-recheck.log"
[[ "$failed" == 0 ]]
python3 -B "$capsule/compare.py" pairs "$out"
(cd "$out"; find . -type f ! -name worker.log ! -name results.sha256 -print0 | sort -z | xargs -0 sha256sum) > "$out/results.sha256"
