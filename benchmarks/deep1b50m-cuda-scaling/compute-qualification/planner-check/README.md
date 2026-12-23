# Resident CAGRA distribution check

This qualification accompanies Figure 6. It compares four ways to distribute
the same self-search across four RTX PRO 6000 Blackwell GPUs. Each fit builds
its own index from the same in-memory Deep1B float matrix. It measures the full
KNN call, including index construction, copies, search, merging and output
assembly. The 1M screen cannot establish 50M speedup.

## CPU checks

From the parent `compute-qualification` directory run

```sh
Rscript --vanilla planner-check/test.R
python3 -B planner-check/test_verify.py
```

The tests exercise uneven reference and query ranges, transfers, timing,
memory limits, malformed and missing evidence, strict recall gates, rotating
fit order and failure handling. They use synthetic data and require no CUDA
device. Synthetic timings are never written to the benchmark output.

## Four-card qualification

Use the [pinned runtime](../runtime/README.md) built from the exact candidate
sources. Both package version numbers can match older builds. Verify the
runtime receipt, source lock, scripts and input against their manifests.
Stage `protocol.R`, `monitor.py`, `runtime/restore.sh` and the `planner-check`
directory under the same working directory layout as here. Use an exclusive
four-card allocation and fresh output paths. The following uses a new
runtime restoration. With an already verified runtime, replace the command
after `--` with `./run-r --vanilla planner-check/run.R "$INPUT" 1000000 4
"$OUT/metrics"` using the wrapper in [paired-worker.sh](../paired-worker.sh).

```sh
set -euo pipefail
export FER_CARDS=4 FER_PLANNER_REPEATS=1
mkdir "$OUT"
sha256sum -c "$RUNNER_MANIFEST"
python3 -B planner-check/verify.py "$INPUT"
nvidia-smi topo -m > "$OUT/topology.txt"
python3 -Bu monitor.py --cards 4 --timeout 300 --out "$OUT/monitor" -- \
  bash runtime/restore.sh "$RUNTIME" "$RECEIPT_SHA" "$SOURCE_SHA" \
  planner-check/run.R "$INPUT" 1000000 4 "$OUT/metrics"
python3 -B planner-check/verify.py "$INPUT" --metrics "$OUT/metrics" \
  --monitor "$OUT/monitor" > "$OUT/audit.json"
```

The input is the same stride-10 fbin prefix as [the four-card
qualification](../README.md). The script verifies the header and the SHA-256
of the first 384,000,000 payload bytes. For an optional short tail check use
131075 in the R command and `--rows 131075` on both verification commands.
The protocol loads the matrix once and scans every row for 256 fixed exact
queries before the timer starts. Seed 4771 defines disjoint 128-query screening
and holdout sets. The KNN uses 30 neighbors, NN-descent with 20 iterations,
graph degrees 32 and 64, search width 4, queue 384 and batches of 4,096.
The configured budgets are 8 GiB of host RAM and 4 GiB per GPU. These govern
the planner's allocation estimates. The monitor samples total process RAM and
device use independently and can miss short peaks.

One sweep checks sharding, two replicated groups of two shards, four full
replicas, and automatic selection. For a timing comparison after screening,
increase `FER_PLANNER_REPEATS` to four and allow sufficient monitor time. The
order rotates so every strategy runs first once. A single sweep includes cold
start effects. The selected automatic route is checked against its recorded
work scores. A planner score is neither a timing nor a measured speedup.

Require `planner-complete.json`, a successful monitor with no remaining CUDA
contexts, and the external audit. Check recall@30 strictly above 0.99 on both
splits for every fit. The runner verifies every row's IDs, self-exclusion,
uniqueness and sorted distances. It recomputes Euclidean distances for all
returned neighbors of the exact queries. The maximum normalized squared
distance error uses |reported² − exact²| / (1 + exact²) and must be at most
0.0001. The per-card query counts, build counts, batch boundaries and transfer
payloads must match the selected distribution. Replicated ranges are inferred
from batch counts, then checked against the per-card row totals. Hybrid mode
also reports the first query on each card.

Use `seconds` for elapsed time. `build_seconds` includes input upload and
replication. `query_wall` includes assembly, which may overlap search.
The substage timers cannot be added to these totals. Device upload, candidate
download and replica counts are logical bytes issued by the program. The
hardware may move additional bytes. Retain the stage receipts, monitor
directory, topology, runtime and source hashes and the final audit together.
The audit reports the maximum concurrent GPU total separately from each
card's peak. Missing utilization samples for short fits carry no performance
interpretation.
