#!/usr/bin/env bash
# One fixed allocation. The outer publisher preserves failures independently.
set -euo pipefail
umask 077
input=$1
origin=$2
receipt=$3
source_sha=$4
py=/opt/conda/bin/python
prefix=/tmp/fastembedr-scaling-runtime/r
export FER_CARDS=4
nvidia-smi --query-gpu=uuid,name --format=csv | tee records/cards.csv
test "$(grep -c 'RTX PRO 6000' records/cards.csv)" -eq 4
nvidia-smi topo -m > records/topology.txt
dd if="$input" of=prefix.fbin bs=4M count=384000008 iflag=count_bytes status=none
test "$(stat -c %s prefix.fbin)" = 384000008
test "$(tail -c +9 prefix.fbin | sha256sum | cut -d' ' -f1)" = ae1fcd3870e3bd244f6cc4c3d0a0ec5bbedaac76e1ad2bd1d52c2ed73a0442e6
test "$(dd if=prefix.fbin bs=4M iflag=count_bytes,skip_bytes skip=8 count=50332800 status=none | sha256sum | cut -d' ' -f1)" = 5ae5184bca64946005459287ae83b9c113cdd9b155524ff988da71e3b1103644
echo "Both input checksums verified"
status=0
"$py" -Bu monitor.py --cards 4 --timeout 360 --out records/check-monitor -- \
    bash restore.sh "$origin" "$receipt" "$source_sha" scale.R prefix.fbin 131075 4 records/check \
    || { tail -25 records/check-monitor/worker.log; status=1; }
test -s records/check/complete.json
# Proceed only after the small numerical and cleanup checks.
test "$status" = 0
test -s "$prefix/library.sha256"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cp "$prefix"/{sources.json,library.sha256,cubins.json} records/
# Keep the R library search path out of RAPIDS's Python process.
cat > run-r <<'EOF'
#!/bin/bash
set -euo pipefail
prefix=/tmp/fastembedr-scaling-runtime/r
export PATH="$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$prefix/lib/R/lib:$prefix/lib:/opt/conda/lib"
export R_LIBS="$prefix/lib/R/library" R_LIBS_USER="$prefix/lib/R/library"
export R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null
unset FAISS_HOME
exec "$prefix/bin/Rscript" "$@"
EOF
chmod 700 run-r
export UMAP_START=$PWD/start.f32
"$py" -Bs score_scale.py start prefix.fbin 1000000 "$UMAP_START"
if [[ $status == 0 ]]; then
echo "Running the one-million-row comparisons"
"$py" -Bu monitor.py --cards 4 --timeout 590 --out records/full-monitor -- \
    ./run-r --vanilla scale.R prefix.fbin 1000000 4 records/full \
    || { tail -25 records/full-monitor/worker.log; status=1; }
echo "Scoring each completed schedule"
"$py" -Bs score_scale.py score prefix.fbin 1000000 records/scores.json || status=1
fi
echo "Replaying the matching fuzzy graphs"
test -s common-knn.rds
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export COMMON_KNN=$PWD/common-knn.rds
export RAPIDS_PYTHON=$py QUALITY_PYTHON=$py RSCRIPT=$PWD/run-r
CUDA_VISIBLE_DEVICES=0 timeout --kill-after=10 340 \
    bash run.sh prefix.fbin 1000000 quality > records/quality.log 2>&1 \
    || { tail -22 records/quality.log; status=1; }
cp -r quality/receipts records/quality
cmp "$UMAP_START" quality/scratch/init.f32
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
echo "Testing local UMAP updates on the shared graph"
bash pair-local.sh "$prefix" || { echo "Local update check failed"; status=1; }
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
echo "Testing KNN placement and routing"
"$py" -B planner-check/verify.py prefix.fbin
"$py" -Bu monitor.py --cards 4 --timeout 300 --out records/planner-monitor -- \
    ./run-r --vanilla planner-check/run.R prefix.fbin 1000000 4 records/planner \
    || { tail -25 records/planner-monitor/worker.log; status=1; }
"$py" -B planner-check/verify.py prefix.fbin --metrics records/planner \
    --monitor records/planner-monitor > records/planner-audit.json || status=1
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader > records/final-contexts.txt
test ! -s records/final-contexts.txt
echo "Finished all arms with status $status"
exit "$status"
