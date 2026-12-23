#!/usr/bin/env bash
# Standalone optimizer diagnostic after scale.R. No allocation or KNN search.
set -euo pipefail
umask 077
prefix=${1:-/tmp/fastembedr-scaling-runtime/r}
export QUALITY_PYTHON=${QUALITY_PYTHON:-/opt/conda/bin/python}
export LOCAL_RUNTIME_PATH="$prefix/lib/R/lib:$prefix/lib:/opt/conda/lib"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LOCAL_SEEDS="42 43 44"
py=$QUALITY_PYTHON
raw=ae1fcd3870e3bd244f6cc4c3d0a0ec5bbedaac76e1ad2bd1d52c2ed73a0442e6
out=records/local-prep
test -d records
test -s common-knn.rds
test "$(stat -c %s start.f32)" = 8000000
test "$(stat -c %s prefix.fbin)" = 384000008
test "$(tail -c +9 prefix.fbin | sha256sum | cut -d' ' -f1)" = "$raw"
test -s "$prefix/bin/local-step.source.sha256"
test -x "$prefix/bin/local-step"
test ! -e pair-reference.f32
test ! -e records/local
mkdir "$out" pair-csr
sha256sum common-knn.rds start.f32 prefix.fbin > "$out/shared.sha256"
sha256sum pair-local.sh pair-pack.R repack.py monitor.py quality.py pair-score.py \
    run.py check.py worker.sh > "$out/runner.sha256"
if [[ -s quality/receipts/native.json ]]; then
  cmp start.f32 quality/scratch/init.f32
  arm=$("$py" -IB - "$raw" <<'PY'
from pathlib import Path
import hashlib,json,sys
r = Path("quality/receipts")
m = json.loads((r/"native.json").read_text())
s = json.loads((r/"source.json").read_text())
ctl = m["matched_controls"]
if (m["rows"] != 1000000 or m["host_test_only"] or
    m["graph_method"] != "reused audited one-GPU CAGRA, NN-descent" or
    m["repair"]["slots"] != 1 or ctl["k"] != 30 or ctl["epochs"] != 200 or
    ctl["negative_rate"] != 5 or ctl["seed"] != 42 or
    s["features_sha256"] != sys.argv[1] or
    s["init_sha256"] != hashlib.sha256(Path("start.f32").read_bytes()).hexdigest()):
    raise ValueError("Mismatched one-card preparation")
arm = "repaired" if m["repair"]["changed_rows"] else "raw"
if arm not in m["arms"]:
    raise ValueError("Missing fuzzy graph")
print(arm)
PY
  )
  base="quality/scratch/$arm-native"
  ln "$base.ptr" pair-csr/ptr
  ln "$base.id" pair-csr/ids
  ln "$base.wt" pair-csr/weights
  ln "$base.f32" pair-reference.f32
  cp quality/receipts/{source,native}.json "$out/"
  echo "existing $arm native fuzzy CSR and direct seed-42 layout" > "$out/origin.txt"
else
  test -x ./run-r
  echo "one-slot repair of common-knn.rds, then fuzzy CUDA CSR" > "$out/origin.txt"
  "$py" -Bu monitor.py --cards 4 --timeout 180 --out "$out/prepare" -- \
    bash -c 'set -euo pipefail
      echo "BEGIN prepare $(date +%s.%N)"
      CUDA_VISIBLE_DEVICES=0 ./run-r --vanilla pair-pack.R
      echo "END prepare $(date +%s.%N)"'
  test -s "$out/preparation.json"
fi
"$py" -Bs repack.py pair-csr pair-graph
sha256sum --strict -c "$out/shared.sha256"
sha256sum pair-csr/* pair-graph/* > "$out/graph.sha256"
# The local driver verifies all pair records and degrees before each upload.
# It supplies both fully synchronized controls. No legacy pair binaries needed.
bash worker.sh "$prefix/bin/local-step" "$prefix/lib/R/library/fastEmbedR/libs/fastEmbedR.so" \
    pair-graph start.f32 prefix.fbin "$raw" records/local 4 all
test "$(cat records/local/status)" = 0
test -s records/local/verified.json
sha256sum --strict -c "$out/shared.sha256"
sha256sum --strict -c "$out/graph.sha256"
sha256sum --strict -c "$out/runner.sha256"
