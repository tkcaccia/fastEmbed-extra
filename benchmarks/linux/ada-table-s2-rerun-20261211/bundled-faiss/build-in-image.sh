#!/usr/bin/env bash
set -Eeuo pipefail
bundle=$1; out=$2; scratch=$3
source "$bundle/runtime-env.sh"
export MAKEFLAGS=-j4 TMPDIR="$scratch/R"
export R_LIBS="$scratch/library" R_LIBS_USER="$scratch/library"
mkdir "$R_LIBS" "$scratch/source"
for package in gpuinfo faissR fastEmbedR; do
    tar -xzf "$bundle/$package.tar.gz" -C "$scratch/source"
    /opt/r46/bin/R CMD INSTALL --preclean --no-multiarch \
        --library="$R_LIBS" "$scratch/source/$package" \
        > "$out/$package.install.log" 2>&1
    ldd "$R_LIBS/$package/libs/$package.so" > "$out/$package.ldd"
    if grep -q 'not found' "$out/$package.ldd"; then exit 1; fi
done
grep -Fq 'Building bundled CPU-only FAISS 1.11.0' "$out/faissR.install.log"
if grep -Eq 'libfaiss([_.-]|\.so)|libmkl[^[:space:]]*\.so' "$out/faissR.ldd"; then
    printf 'The CPU-only faissR build linked an external Faiss or MKL library.\n' >&2
    exit 1
fi
printf 'Bundled native Faiss checked.\n' > "$out/faiss-library-verified.txt"
