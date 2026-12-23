#!/usr/bin/env bash
# Load the exact CPU-prebuilt environment before executing the supplied R test.
set -euo pipefail
umask 077
[[ $# -ge 4 && -s $4 ]]
origin=$1
receipt=$2
source_lock=$3
shift 3
work=/tmp/fastembedr-scaling-runtime
prefix=$work/r
mkdir "$work"
/opt/conda/bin/python -IB - "$origin" "$receipt" "$source_lock" "$work" <<'PY'
import hashlib, json, re, sys
from pathlib import Path

origin, receipt_id, source_id, work = sys.argv[1:]
body = (Path(origin) / "receipt.json").read_bytes()
if len(body) > 16384 or hashlib.sha256(body).hexdigest() != receipt_id:
    raise RuntimeError("Unexpected build receipt")
record = json.loads(body)
if (record["scope"] != "cpu-built-sm120-no-device-fits" or
        record["source_lock_sha256"] != source_id or
        not re.fullmatch("[0-9a-f]{64}", source_id) or
        not 0 < record["archive_bytes"] <= 4 * 1024**3):
    raise RuntimeError("Unexpected build identity")
h = hashlib.sha256()
size = 0
with (Path(origin) / "runtime.tar.gz").open("rb") as src, \
        (Path(work) / "runtime.tar.gz").open("xb") as dst:
    for block in iter(lambda: src.read(4 * 1024**2), b""):
        size += len(block)
        if size > record["archive_bytes"]:
            raise RuntimeError("Runtime exceeds its declared size")
        h.update(block)
        dst.write(block)
if h.hexdigest() != record["archive_sha256"] or size != record["archive_bytes"]:
    raise RuntimeError("Runtime archive failed verification")
print(json.dumps(record, sort_keys=True))
PY
# Only unpack the builder's authenticated archive into its original prefix.
tar --no-same-owner -C "$work" -xzf "$work/runtime.tar.gz" r
(
    cd "$prefix"
    printf '%s  sources.json\n' "$source_lock" | sha256sum --strict -c -
    sha256sum --strict -c library.sha256
)
export PATH="$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$prefix/lib/R/lib:$prefix/lib:/opt/conda/lib"
unset FAISS_HOME
for pkg in faissR fastEmbedR; do
    ldd "$prefix/lib/R/library/$pkg/libs/$pkg.so" > "$work/$pkg.ldd"
    if grep -Ei 'not found|libfaiss[._-]' "$work/$pkg.ldd"; then exit 1; fi
done
export R_LIBS="$prefix/lib/R/library" R_LIBS_USER="$prefix/lib/R/library"
export R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$prefix/bin/Rscript" --vanilla -e '
    library(fastEmbedR)
    requested <- as.integer(Sys.getenv("FER_CARDS", "2"))
    stopifnot(requested %in% c(1L,2L,4L,8L),
        fastEmbedR:::massive_nccl_available_cpp(),
        fastEmbedR:::massive_cuda_device_count_cpp() == requested,
        fastEmbedR:::embedding_cuda_available_cpp())
    print(sessionInfo())'
exec "$prefix/bin/Rscript" --vanilla "$@"
