# UMAP update frequency and communication

These are research diagnostics. The package API and the published Figure 6
measurements are unchanged. One GPU can check the arithmetic of the
coordinated optimizer with an arbitrary number of updates. That experiment
does not time communication across multiple GPUs.

## Controls

Use a fixed, audited 30-neighbor graph and a shared uniform float32 start
from the parent score_scale.py script. Do not recompute KNN, spectral
initialization, or distances inside the optimizer clock. Use CUDA on a
dedicated allocation. Record the exact source checkout, runtime and binary
checksums. Relative to the 200-epoch synchronized optimizer, each candidate
splits every epoch into groups. Each directed edge is visited once per epoch.
The epoch index, sampling schedule, negative draws and learning rate are
unchanged. Each group sees coordinates after the preceding update. The
clamp therefore also applies more frequently. This is a change in numerical
behavior that needs quality testing.

- split.cu takes a 1M directed CSR. A positive group count assigns
  consecutive blocks of eight source rows to alternating groups. Negative
  counts cut every row into contiguous intervals of neighbor IDs. The
  latter may be sensitive to ID order and warp underuse.
- pair-step.cu consumes the native symmetric tile format, with a directory
  of at most 4,096 pair records per block. Each group visits a contiguous
  fraction of every block. Both directions use the same snapshot and
  distinct random keys. Every rank owns a disjoint interval of blocks.
  Changing the rank count never changes the grouping. The global iteration
  uses the production fixed-point reduction and coordinate gather. The
  control processes all pairs in one group. The input is resident during
  optimization, with a 12 GiB per-card budget for the probe and a 512 MiB
  allocation reserve. Files may be staged in bounded chunks. This test
  covers up to 50M rows and does not establish billion-row capacity.
- host/ checks the same per-edge formulas under OpenMP. locality/ counts
  remote rows needed for real scheduled positive edges and random negatives.
  These diagnostics never infer a measured GPU speedup from CPU work.

## Reproduce

Use a fresh output directory per case. Build from the configured package
source that generated the installed library. The source directory argument
below is the package src directory with its generated Makevars. Set the R
and CUDA dynamic library paths and PYTHONPATH to the sibling quality-matched
directory two levels above this folder. The scripts use little-endian data.

```sh
set -eu
bash make-probe.sh "$SRC" "$LIB" "$TMP/split"
bash make-probe.sh "$SRC" "$LIB" "$TMP/pair-step" pair-step.cu
g++ -std=c++17 -Wall -Wextra -Werror -O3 audit.cpp -o "$TMP/check"
mkdir "$TMP/csr"
Rscript save-csr.R 1000000 "$IDS" "$DIST" "$TMP/csr"
python3 repack.py "$TMP/csr" "$TMP/one"
python3 ../score_scale.py start "$FBIN" 1000000 "$TMP/start"
"$TMP/check" "$TMP/one" 1000000
mkdir "$TMP/out"
python3 ../monitor.py --cards 1 --timeout 300 --out "$TMP/out/watch" -- \
  "$TMP/split" "$TMP/csr" "$TMP/start" "$TMP/out" 1000000 200 \
  42:1 42:2 42:4 42:8 42:-4
python3 score.py "$FBIN" 1000000 "$TMP/out"
```

For 10M and 50M, use saved one-based, row-major IDs and Euclidean distances
with their original graph-audit.json. Run the input integrity checks before
allocating GPUs. To test multiple GPUs use an exclusive allocation and
replace both occurrences of the card count in the command below. Compare
one-group outputs against the same-device baseline. Require coordinate hash
agreement between different card counts at each identical group setting.
Use the RANK lines for rank ID, pair count and seconds in edge work,
reduction, coordinate update and gather. Include NCCL setup separately in
any whole-call timing.

```sh
set -eu
python3 verify_graph.py "$KNN" "$N"
mkdir "$TMP/graph"
Rscript make-pairs.R "$N" "$KNN" "$TMP/graph/graph" 3
"$TMP/check" "$TMP/graph" "$N"
python3 ../score_scale.py start "$FBIN" "$N" "$TMP/init"
mkdir "$TMP/fit"
python3 ../monitor.py --cards 1 --timeout 1000 --out "$TMP/fit/watch" -- \
  "$TMP/pair-step" "$TMP/graph" "$TMP/init" "$TMP/fit" "$N" 200 \
  --cards=1 42:1 42:4
python3 score.py "$FBIN" "$N" "$TMP/fit"
```

All scores use exact ranks within a fixed sample of 2,000 rows, sampled
after a full-data fit. Each entire layout is checked for finite coordinates
and a nonzero extent on both axes. These scores measure embedding quality,
not CAGRA neighbor recall.

## Checking the graph thresholds on a CPU

Run the following with a C++17 compiler, R, float and a matching installation
of fastEmbedR. Use the exact package source tree that produced the installed
library. Supply a fresh output filename.

```sh
CUDA_VISIBLE_DEVICES="" Rscript --vanilla check-pruning.R "$FASTEMBEDR_SOURCE" "$OUT/pruning.json"
```

The script constructs a 131,137-row rank-30 fixture with three row tiles,
reciprocal and one-way links, all-zero rows, and very small fuzzy weights.
It builds the packed pairs and resident CSR with fastEmbedR. It also extracts
the scalar membership, union and scheduling functions from the supplied
CUDA source and compiles them for the CPU. A host sort replaces the device
sort. This check does not exercise GPU execution or communication.

Each packed pair represents two directed edges. Compare their endpoints
and float32 weights after the resident CSR rule drops weights at or below
10⁻⁶. The separate 200-epoch eligibility rule accepts weights at or above
1/200 when the maximum weight is one. Epoch indices run from 0 through
199, so an edge with period exactly 200 is eligible yet never sampled.
The check covers these boundaries, the first positive epoch and the number
of negative samples per edge. It reports the first active epoch's negative
draws before and after excluding the two endpoints.
