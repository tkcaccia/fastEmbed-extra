#!/usr/bin/env bash
# Inside one existing, exclusive allocation. No job-control or upload commands.
# Run under publish_worker.py in a fresh directory containing the sealed assets.
set -euo pipefail
umask 077
[[ $# == 6 && -d records && ! -e work ]]
source_fbin=$1
runtime=$2
receipt_sha=$3
source_sha=$4
export FER_CARDS=$5
limit=$6
[[ $FER_CARDS =~ ^(1|2|4|8)$ && $limit =~ ^[1-9][0-9]*$ && $limit -le 7200 ]]
[[ $receipt_sha =~ ^[0-9a-f]{64}$ && $source_sha =~ ^[0-9a-f]{64}$ ]]
prefix=/tmp/fastembedr-scaling-runtime/r
source ./prepare-worker.sh
# The worker owns all three fits in this process. If a common graph is
# specified, validate both paths before starting any measurements.
if [[ -n ${FER_FIGURE6_GRAPH_RDS:-} || -n ${FER_FIGURE6_GRAPH_SHA256:-} ]]; then
    [[ -f ${FER_FIGURE6_GRAPH_RDS:-} && -r ${FER_FIGURE6_GRAPH_RDS:-} &&
       ${FER_FIGURE6_GRAPH_SHA256:-} =~ ^[0-9a-f]{64}$ ]]
fi
# No KNN time is charged to either embedding.
"$py" -Bu monitor.py --cards "$FER_CARDS" --timeout "$limit" --out records/monitor -- \
    taskset --cpu-list "$cores" bash restore.sh "$runtime" "$receipt_sha" "$source_sha" \
    measure.R work records/fit "$FER_CARDS" exact-50m.csv "$prefix/lib/validate-knn.so" \
    || { tail -25 records/monitor/worker.log; exit 1; }
cp "$prefix"/{library.sha256,sources.json,cubins.json} records/
test -s records/fit/complete.json
"$py" -IB inputs.py recall work records work/predicted.csv
test -s records/fit/embedding-graph.json
if [[ -n ${FER_FIGURE6_GRAPH_RDS:-} ]]; then
    "$py" -IB inputs.py recall work records work/frozen.csv --output records/frozen-recall.json
fi
for method in tsne umap; do
    "$py" -IB inputs.py score work records "$method" "work/$method.f32"
done
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader > records/final-contexts.txt
test ! -s records/final-contexts.txt
