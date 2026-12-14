#!/usr/bin/env bash
set -Eeuo pipefail
recipe=$1 image=$2 overlay=$3 input=$4 out=$5
awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status > "$out/cpu-mask"
export APPTAINERENV_CUDA_VISIBLE_DEVICES='' APPTAINERENV_TZ=UTC
export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_OPENBLAS_NUM_THREADS=4 APPTAINERENV_MKL_NUM_THREADS=4
export APPTAINERENV_R_ENVIRON_USER=/dev/null APPTAINERENV_R_PROFILE_USER=/dev/null
common=(apptainer exec --cleanenv --no-home --bind "$recipe:$recipe:ro"
    --bind "$input:$input:ro" --bind "$out:$out:rw")
i=0
for variant in published latest latest published published latest; do
    ((++i))
    group="$out/$i-$variant"
    mkdir "$group"
    layers=()
    export APPTAINERENV_R_LIBS=/opt/cagra-library APPTAINERENV_R_LIBS_USER=/opt/cagra-library
    if [[ "$variant" == latest ]]; then
        layers=(--overlay "$overlay:ro")
        export APPTAINERENV_R_LIBS=/opt/fer-ada-latest/library:/opt/cagra-library
        export APPTAINERENV_R_LIBS_USER=/opt/fer-ada-latest/library
    fi
    timeout --signal=TERM --kill-after=15s 150 \
        "${common[@]}" "${layers[@]}" "$image" /opt/r46/bin/Rscript --vanilla \
        "$recipe/compare.R" "$input" "$group" "$variant" > "$group/session.log" 2>&1
done
