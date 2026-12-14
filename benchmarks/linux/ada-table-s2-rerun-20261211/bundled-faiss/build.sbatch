#!/usr/bin/env bash
#SBATCH --job-name=fer-s2-bundled
#SBATCH --partition=ada
#SBATCH --account=immunology
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:45:00
set -Eeuo pipefail
umask 077
bundle=$(realpath -e -- "$1")
source "$bundle/ada-common.sh"
ada_cpu_guard 4
[[ "${SLURM_JOB_ACCOUNT:-}" == immunology && "${SLURM_JOB_NUM_NODES:-}" == 1 ]]
bundle=$(safe_scratch_path "$bundle")
parent=$(safe_scratch_path "$2")
out="$parent/build-$SLURM_JOB_ID"
mkdir "$out"
phase=admission
scratch=
finish() {
    local rc=$?
    trap - EXIT
    [[ "$scratch" != /tmp/fer-ada-latest.* ]] || rm -rf -- "$scratch"
    [[ ! -f "$out/runtime-overlay.img.part" ]] || rm -- "$out/runtime-overlay.img.part"
    printf '%s\t%s\t%s\n' "$SLURM_JOB_ID" "$phase" "$rc" > "$out/terminal.tsv.part"
    mv -T -- "$out/terminal.tsv.part" "$out/terminal.tsv"
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
check_bundle "$bundle" > "$out/controls-verified.log"
quota -w -v > "$out/shared-quota-before.txt"
quota_free=$(awk '/:hpc-scratch/ {printf "%.0f", ($3-$2) * 1024}' \
    "$out/shared-quota-before.txt")
available=$(df -Pk "$out" | awk 'NR == 2 {printf "%.0f", $4 * 1024}')
(( quota_free >= 2**30 && available >= 2**30 ))
IFS=$'\t' read -r expected base < "$bundle/base-image.tsv"
base=$(safe_scratch_path "$base")
stamp=$(image_identity "$base")
phase=verify_base
printf '%s  %s\n' "$expected" "$base" | sha256sum --check --strict \
    > "$out/base-verified.log"
scratch=$(mktemp -d /tmp/fer-ada-latest.XXXXXXXX)
mkdir "$scratch"/{R,container,cache}
export APPTAINER_TMPDIR="$scratch/container" APPTAINER_CACHEDIR="$scratch/cache"
export SINGULARITY_TMPDIR="$APPTAINER_TMPDIR" SINGULARITY_CACHEDIR="$APPTAINER_CACHEDIR"
runtime=$(container_tool)
phase=compile
srun --exact --cpu-bind=cores --nodes=1 --ntasks=1 --cpus-per-task=4 \
    timeout --signal=TERM --kill-after=30s 5400 \
    "$runtime" exec --cleanenv --no-home --pwd "$out" \
    --bind "$bundle:$bundle:ro" --bind "$out:$out:rw" \
    --bind "$scratch:$scratch:rw" "$base" \
    /bin/bash "$bundle/build-in-image.sh" "$bundle" "$out" "$scratch" \
    > "$out/compile.log" 2>&1
phase=seal_overlay
library="$scratch/library"
(cd "$library" && find . -type f -print0 | LC_ALL=C sort -z | \
    xargs -0 sha256sum > "$out/library.sha256")
tree="$scratch/overlay"
prefix="$tree/upper/opt/fer-ada-latest"
mkdir -p "$prefix" "$tree/work"
mv -- "$library" "$prefix/library"
install -m 0444 "$bundle/source-lock.tsv" "$prefix/source-lock.tsv"
overlay="$scratch/runtime-overlay.img"
library_kib=$(du -sk "$prefix" | awk '{print $1}')
(( library_kib < 1024 * 256 ))
truncate -s 384M "$overlay"
/usr/sbin/mkfs.ext3 -q -F -d "$tree" "$overlay"
phase=smoke
# Qualify the public resident CPU path before publishing the overlay.
srun --exact --cpu-bind=cores --nodes=1 --ntasks=1 --cpus-per-task=4 \
    timeout --signal=TERM --kill-after=15s 300 \
    "$runtime" exec --cleanenv --no-home --pwd "$scratch" \
    --overlay "$overlay:ro" --bind "$bundle:$bundle:ro" \
    --bind "$scratch:$scratch:rw" --bind "$out:$out:ro" "$base" \
    /bin/bash -c '
        set -Eeuo pipefail
        source "$1/runtime-env.sh"
        export R_LIBS=/opt/fer-ada-latest/library R_LIBS_USER=/opt/fer-ada-latest/library
        export TMPDIR="$2/R" OMP_NUM_THREADS=2
        cmp -- "$1/source-lock.tsv" /opt/fer-ada-latest/source-lock.tsv
        (cd "$R_LIBS" && sha256sum --check --strict "$3/library.sha256")
        /opt/r46/bin/Rscript --vanilla "$1/smoke.R"
        export NUMBA_CACHE_DIR="$2/cache" CUPY_CACHE_DIR="$2/cache"
        /opt/conda/bin/python -c "import numpy, sklearn, openTSNE, umap; print(\"Python comparators\", numpy.__version__, sklearn.__version__, openTSNE.__version__, umap.__version__)"
    ' verify "$bundle" "$scratch" "$out" > "$out/native-smoke.log" 2>&1
grep -Fxq "PASS clean CPU packages and resident PCA/KNN" "$out/native-smoke.log"
[[ "$stamp" == "$(image_identity "$base")" ]]
phase=publish
cp -- "$bundle/source-lock.tsv" "$out/source-lock.tsv"
printf '%s\t%s\t%s\n' "$expected" "$base" "$stamp" > "$out/image-identity.tsv"
cp --sparse=always -- "$overlay" "$out/runtime-overlay.img.part"
chmod 0444 "$out/runtime-overlay.img.part"
mv -T -- "$out/runtime-overlay.img.part" "$out/runtime-overlay.img"
(cd "$out" && sha256sum source-lock.tsv image-identity.tsv runtime-overlay.img \
    library.sha256 native-smoke.log faissR.ldd faiss-library-verified.txt > runtime.sha256)
phase=verified
