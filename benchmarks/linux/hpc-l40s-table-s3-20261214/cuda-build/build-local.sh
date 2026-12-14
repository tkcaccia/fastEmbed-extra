#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    echo 'Usage: build-local.sh BASE_SIF SOURCE_BUNDLE NEW_BUILD_DIRECTORY' >&2
    exit 2
fi

expected_base=${FER_IMAGE_BASE_SHA256:-}
if [[ -n $expected_base && ! $expected_base =~ ^[a-f0-9]{64}$ ]]; then
    echo 'FER_IMAGE_BASE_SHA256 must be a lowercase SHA-256 digest' >&2
    exit 2
fi

recipe=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
base=$(realpath -e -- "$1")
inputs=$(realpath -e -- "$2")
mkdir -- "$3"
work=$(realpath -e -- "$3")
phase=inputs
locked_base_stamp=
finish() {
    local rc=$?
    trap - EXIT
    rm -rf -- "$work/tmp" "$work/cache"
    rm -f -- "$work/resident-cuda.part.sif" "$work/image-inputs.tar"
    printf '%s\n' "$rc" > "$work/build.exit"
    printf '%s\t%s\n' "$phase" "$rc" > "$work/preverify.tsv"
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
runtime=$(command -v apptainer || command -v singularity)

mkdir "$work/input" "$work/tmp" "$work/cache"
cp "$inputs"/{source-lock.tsv,package.sha256,*-source.tar.gz} "$work/input/"
cp "$recipe"/{build-packages.sh,verify.R} "$work/input/"
(cd "$work/input" && sha256sum -c package.sha256)
for package in gpuinfo faissR fastEmbedR; do
    archive="$work/input/$package-source.tar.gz"
    description="source/$package/DESCRIPTION"
    if ! tar -xOzf "$archive" "$description" > /dev/null; then
        printf '%s requires %s\n' "${archive##*/}" "$description" >&2
        exit 2
    fi
done
tar -C "$work/input" -cf "$work/image-inputs.tar" .
phase=verify_base
locked_base_stamp=$(stat -Lc '%i:%s:%y:%z' -- "$base")
base_sha=$(sha256sum "$base" | cut -d ' ' -f 1)
[[ "$locked_base_stamp" == "$(stat -Lc '%i:%s:%y:%z' -- "$base")" ]]
printf '%s  %s\n' "$base_sha" "$base" > "$work/base.sha256"
if [[ -n $expected_base && $base_sha != "$expected_base" ]]; then
    printf 'Base image checksum differs: expected %s, observed %s\n' \
        "$expected_base" "$base_sha" >&2
    exit 2
fi

sed -e "s|@BASE@|$base|g" -e "s|@INPUT@|$work/image-inputs.tar|g" \
    -e "s|@BASE_SHA@|$base_sha|g" "$recipe/candidate.def" \
    > "$work/candidate.def"
export SINGULARITY_TMPDIR="$work/tmp" SINGULARITY_CACHEDIR="$work/cache"
export APPTAINER_TMPDIR="$SINGULARITY_TMPDIR" APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
export CUDA_VISIBLE_DEVICES='' APPTAINERENV_CUDA_VISIBLE_DEVICES='' SINGULARITYENV_CUDA_VISIBLE_DEVICES=''
phase=compile
timeout --kill-after=30s 45m "$runtime" build --fakeroot --disable-cache \
    "$work/resident-cuda.part.sif" "$work/candidate.def" \
    > "$work/build.log" 2>&1

"$runtime" exec --cleanenv --no-home "$work/resident-cuda.part.sif" \
    cat /opt/cagra-manifest/source-lock.tsv > "$work/installed-source-lock.tsv"
cmp "$work/input/source-lock.tsv" "$work/installed-source-lock.tsv"
"$runtime" exec --cleanenv --no-home "$work/resident-cuda.part.sif" \
    cat /opt/cagra-manifest/verify.log > "$work/verify.log"
[[ "$locked_base_stamp" == "$(stat -Lc '%i:%s:%y:%z' -- "$base")" ]]
chmod 0444 "$work/resident-cuda.part.sif"
mv -- "$work/resident-cuda.part.sif" "$work/resident-cuda.sif"
(cd "$work" && sha256sum resident-cuda.sif > image.sha256)
phase=compiled
printf 'COMPILED_AND_CPU_SMOKE_PASSED\n' > "$work/build.terminal"
