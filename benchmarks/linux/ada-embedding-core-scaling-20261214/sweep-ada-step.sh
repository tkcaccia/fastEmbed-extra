#!/usr/bin/env bash
set -euo pipefail
runtime=$1
image=$2
out=$3
controls=$4
input=$5
method=$6
seed=$7
workers=$8
python3 - "$out" "$input" "$method" "$seed" "$workers" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import random
import sys

output, source, method, seed, workers = sys.argv[1:]
output = Path(output)
workers = int(workers)
dataset, n, d, digest = (output / "input.tsv").read_text().strip().split("\t")
n, d = int(n), int(d)
cpus = sorted(os.sched_getaffinity(0))
physical = set()
for cpu in cpus:
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    physical.add(tuple((topology / name).read_text().strip() for name in
                       ("physical_package_id", "core_id")))
if len(physical) != workers:
    raise RuntimeError(f"Bound to {len(physical)} physical cores for {workers} workers")
graph = output / "graph"
plan = dict(dataset=dataset, rows=n, features=d, input=source,
    input_sha256=digest, neighbors=str(graph), output=str(output),
    backend="cpu", storage="resident", method=method, seed=int(seed),
    workers=workers, library="/opt/fer-ada-latest/library", logical_cpu_ids=cpus,
    physical_cpu_count=len(physical),
    quality_rows=sorted(random.Random(20261124).sample(range(1, n + 1), min(n, 2000))),
    neighbor_manifest_sha256=hashlib.sha256((graph / "SHA256SUMS").read_bytes()).hexdigest())
(output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
PY
command=$(command -v apptainer || command -v singularity)
/usr/bin/time -v -o "$out/process-peak.txt" \
    "$command" exec --cleanenv --no-home --pwd "$out" \
    --overlay "$runtime/runtime-overlay.img:ro" \
    --bind /scratch/firenze/NN:/scratch/firenze/NN \
    "$image" bash -c '
        set -euo pipefail
        controls=$1
        output=$2
        source "$controls/runtime-env.sh"
        library=/opt/fer-ada-latest/library
        cmp "$output/source-lock.tsv" /opt/fer-ada-latest/source-lock.tsv
        export R_LIBS="$library" R_LIBS_USER="$library" TMPDIR="$output/tmp" OMP_NUM_THREADS="$3"
        exec /opt/r46/bin/Rscript --vanilla "$controls/measure-embedding.R" \
            "$output/plan.json" "$controls/fit-precomputed.R" \
            "$controls/embedding-neighbors.R"
    ' fer-s9s10 "$controls" "$out" "$workers"
