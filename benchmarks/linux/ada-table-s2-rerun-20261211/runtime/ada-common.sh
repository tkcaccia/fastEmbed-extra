#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

ada_cpu_guard() {
    local cores=$1
    [[ "${SLURM_JOB_ID:-}" =~ ^[1-9][0-9]*$ &&
        "${SLURM_JOB_PARTITION:-}" == ada &&
        "${SLURM_CPUS_PER_TASK:-}" == "$cores" &&
        -z "${SLURM_JOB_GPUS:-}" && -z "${SLURM_STEP_GPUS:-}" ]]
}

safe_scratch_path() {
    local resolved
    resolved=$(realpath -e -- "$1") || return 1
    [[ "$resolved" == /scratch/firenze/NN/* &&
        "$resolved" != *[,$'\n':]* ]] || return 1
    printf '%s\n' "$resolved"
}

check_bundle() {
    (cd "$1" && sha256sum --check --strict controls.sha256)
}

image_identity() {
    stat -Lc '%d:%i:%s:%y:%z' -- "$1"
}

input_identities() {
    local input_dir=$1 name
    for name in shared-knn.indices.u32 shared-knn.distances.f32 pca.init.f32; do
        printf '%s\t%s\n' "$name" "$(image_identity "$input_dir/$name")"
    done
}

container_tool() {
    command -v apptainer || command -v singularity
}

container_scratch() {
    mkdir -- "$out/container-tmp" "$out/container-cache"
    export APPTAINER_TMPDIR="$out/container-tmp" APPTAINER_CACHEDIR="$out/container-cache"
    export SINGULARITY_TMPDIR="$APPTAINER_TMPDIR" SINGULARITY_CACHEDIR="$APPTAINER_CACHEDIR"
}

owned_finish() {
    local status=$?
    trap - EXIT
    printf '%s\t%s\t%s\n' "$SLURM_JOB_ID" "$phase" "$status" \
        > "$out/terminal.tsv"
    exit "$status"
}
