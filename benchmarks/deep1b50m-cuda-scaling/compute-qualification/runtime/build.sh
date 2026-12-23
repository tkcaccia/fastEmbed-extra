#!/usr/bin/env bash
# CPU prebuild in the pinned RAPIDS container. No device access or job launch.
set -euo pipefail
umask 077
out=$1
[[ $# == 1 && "$out" == /results/* && ! -e "$out" ]]
bundle=$(cd "$(dirname "$0")" && pwd)
work=/tmp/fastembedr-scaling-runtime
prefix=$work/r
mkdir "$work"
mkdir "$work/src"
cd "$bundle"
sha256sum --strict --check SHA256SUMS
export CUDA_VISIBLE_DEVICES='' CONDA_OVERRIDE_CUDA=12.9 MAKEFLAGS=-j4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null
export CUDA_HOME=/opt/conda CUVS_HOME=/opt/conda NCCL_HOME=/opt/conda
unset FAISS_HOME
export JAVA_HOME=''
for kind in conda compiler; do
    target=$prefix
    if [[ $kind == compiler ]]; then target=$work/tools; fi
    { echo '@EXPLICIT'; cat "$kind.lock"; } > "$work/$kind.explicit"
    mamba create -y -p "$target" --file "$work/$kind.explicit" \
        > "$work/$kind.log" 2>&1 || { tail -60 "$work/$kind.log"; exit 1; }
done
export PATH="$work/tools/bin:$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$prefix/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}"
test -x "$work/tools/bin/patch"
test ! -e "$prefix/lib/libfaiss.so"
export CUDAHOSTCXX="$work/tools/bin/x86_64-conda-linux-gnu-g++"
export FAISSR_CUDA_FLAGS="-ccbin=$CUDAHOSTCXX"
"$CUDA_HOME/bin/nvcc" --version | grep 'V12.9.86'
test -f "$NCCL_HOME/include/nccl.h"
test -f "$CUVS_HOME/include/cuvs/neighbors/cagra.h"
url=$(grep '/libcufft-dev-11\.4\.1\.4-' rapids.lock)
[[ $(wc -l <<< "$url") == 1 ]]
mamba install -y -p "$CUDA_HOME" --no-deps "$url" > "$work/cufft.log" 2>&1 \
    || { tail -60 "$work/cufft.log"; exit 1; }
for kind in conda compiler rapids; do
    case $kind in
        conda) target=$prefix;;
        compiler) target=$work/tools;;
        rapids) target=$CUDA_HOME;;
    esac
    mamba list -p "$target" --explicit > "$work/$kind.txt"
    grep '^https://' "$work/$kind.txt" | LC_ALL=C sort | diff -u "$kind.lock" -
done

export R_LIBS="$prefix/lib/R/library" R_LIBS_USER="$prefix/lib/R/library"
export FAISSR_USE_CUDA=1 FAISSR_REQUIRE_CUDA=1 FAISSR_CUDA_ARCH=120
export FAISSR_SKIP_CUDA_RUNTIME_CHECK=1 FAISSR_CUDA_PTX_ARCH=none
export FAISSR_USE_CUVS=1 FAISSR_REQUIRE_CUVS=1 FAISSR_USE_CUVS_COMPACT=1
export FAISSR_REQUIRE_FAISS=1 FAISSR_FAISS_SOURCE=bundled
export FASTEMBEDR_USE_CUDA=1 FASTEMBEDR_REQUIRE_CUDA=1
export FASTEMBEDR_USE_NCCL=1 FASTEMBEDR_CUDA_ARCH=120
export FASTEMBEDR_USE_ORDERED_SPECTRAL=1 FASTEMBEDR_USE_PACKED_TSNE=0
tar -xzf gpuinfo-source.tar.gz -C "$work/src"
for pkg in faissR fastEmbedR; do tar -xf "$pkg.tar" -C "$work/src"; done
for pkg in Rcpp_1.1.2.tar.gz float_0.3-4.tar.gz jsonlite_2.0.0.tar.gz \
    gpuinfo faissR fastEmbedR; do
    target="$work/src/$pkg"
    if [[ $pkg == *.tar.gz ]]; then target="$bundle/$pkg"; fi
    echo "Installing $pkg"
    opts=()
    if [[ $pkg == faissR ]]; then
        opts=(--configure-args=--with-faiss=bundled)
    fi
    "$prefix/bin/R" CMD INSTALL --preclean "${opts[@]}" -l "$R_LIBS" "$target" \
        > "$work/$pkg.log" 2>&1 || { tail -90 "$work/$pkg.log"; exit 1; }
done
grep -F 'Bundled CPU FAISS static library built successfully.' "$work/faissR.log"
"$prefix/bin/Rscript" --vanilla -e '
    library(fastEmbedR)
    stopifnot(fastEmbedR:::massive_nccl_available_cpp(),
        faissR:::file_cagra_compact_supported_cpp())
    print(sessionInfo())' | tee "$prefix/sessionInfo.txt"
export LD_LIBRARY_PATH="$prefix/lib/R/lib:$LD_LIBRARY_PATH"
if [[ -s $bundle/build-validator.sh ]]; then
    bash "$bundle/build-validator.sh" "$prefix/lib/validate-knn.so"
fi
if [[ -s $bundle/build-local.sh ]]; then
    driver="$prefix/bin/local-step"
    bash "$bundle/build-local.sh" "$work/src/fastEmbedR/src" \
        "$R_LIBS/fastEmbedR/libs/fastEmbedR.so" "$driver" "$prefix"
    mv "$driver.o" "$work/local-step.o"
    /opt/conda/bin/python -IB "$bundle/verify-cubins.py" --fatbin "$driver" 120
fi
for pkg in gpuinfo faissR fastEmbedR; do
    library="$R_LIBS/$pkg/libs/$pkg.so"
    ldd "$library" > "$prefix/$pkg-ldd.txt"
    if grep -Ei 'not found|libfaiss[._-]' "$prefix/$pkg-ldd.txt"; then
        exit 1
    fi
done
nm -D "$R_LIBS/faissR/libs/faissR.so" > "$work/knn.sym"
for name in cuvsCagraIndexGetGraph cuvsCagraIndexFromArgs; do
    grep -E " $name(@.*)?$" "$work/knn.sym"
done
nm -D --defined-only "$R_LIBS/fastEmbedR/libs/fastEmbedR.so" > "$work/fit.sym"
for name in massive_tsne_multigpu_attraction_seconds \
    massive_umap_multigpu_timings resident_pca_cuda_cross; do
    grep -E " fastembedr_$name$" "$work/fit.sym"
done
/opt/conda/bin/python -IB verify-cubins.py "$prefix" 120 | tee "$prefix/cubins.json"
cp sources.json SHA256SUMS "$prefix/"
(
    cd "$prefix"
    sha256sum bin/Rscript sources.json SHA256SUMS cubins.json \
       lib/R/library/{gpuinfo,faissR,fastEmbedR}/libs/*.so > library.sha256
    if [[ -s lib/validate-knn.so ]]; then
        sha256sum lib/validate-knn.so >> library.sha256
    fi
    if [[ -x bin/local-step ]]; then
        sha256sum bin/local-step bin/local-step.source.sha256 >> library.sha256
    fi
    sha256sum --strict -c library.sha256
)
tar -C "$work" -czf "$work/runtime.tar.gz" r
test "$(stat -c %s "$work/runtime.tar.gz")" -le 4294967296
mkdir "$out"
cp "$work/runtime.tar.gz" "$out/"
# Read the mounted object back before writing the completion receipt.
(cd "$work" && sha256sum runtime.tar.gz) > "$work/runtime.sha256"
(cd "$out" && sha256sum --strict -c "$work/runtime.sha256")
/opt/conda/bin/python -IB - "$work" "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
work, out = map(Path, sys.argv[1:])
receipt = dict(scope="cpu-built-sm120-no-device-fits",
    archive_sha256=(work / "runtime.sha256").read_text().split()[0],
    archive_bytes=(work / "runtime.tar.gz").stat().st_size,
    source_lock_sha256=hashlib.sha256(Path("sources.json").read_bytes()).hexdigest(),
    manifest_sha256=hashlib.sha256(Path("SHA256SUMS").read_bytes()).hexdigest(),
    sources=json.loads(Path("sources.json").read_bytes()),
    cubins=json.loads((work / "r/cubins.json").read_bytes()))
body = (json.dumps(receipt, sort_keys=True) + "\n").encode()
with (out / "receipt.json").open("xb") as stream:
    stream.write(body)
if (out / "receipt.json").read_bytes() != body:
    raise RuntimeError("Receipt readback failed")
print(json.dumps(dict(receipt_sha256=hashlib.sha256(body).hexdigest(), **receipt)))
PY
