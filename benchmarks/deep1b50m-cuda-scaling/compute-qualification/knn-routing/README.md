# Adaptive CAGRA partition routing

This is a CPU feasibility study for the resident multi-GPU benchmark. The
routing header is used only by the standalone diagnostic programs.
The native implementation assigns each reference to a single spatial shard,
visits extra shards near boundaries, restores the global row numbers of the
packed candidates, and uses the existing self-excluding global merge. This
avoids duplicate reference indexes. One query mask byte per row supports
two to eight logical cards.

The [two-partition comparison](TWO.md) evaluates a shared cutoff and
separate cutoffs on the same disjoint panel. It includes the 1M CUDA
search test and frozen 10M and 50M CPU coverage checks.

## Deep1B measurements

The first million stride-10 vectors (phase 9) have 96 features. We fitted
centers and additive distance adjustments on 65,536 training vectors. The
adjustments balance reference counts. The margin for a partition is its
adjusted squared distance above the best adjusted distance, divided by the
unadjusted squared distance to the winning center, with a floor of 1e-12.
We used 512 separate queries to select a cutoff for 99.9% routing coverage.
For those and 1,024 independent test queries we enumerated all million
vectors in double precision, excluded self and broke ties by row number.

| Partitions | Fixed two coverage | Best possible two | Adaptive coverage | Mean visited | Busiest partition, queries | Largest index vs equal share |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 97.17% | 98.32% | 99.928% | 2.452 | 66.39% | 1.006× |
| 8 | 91.81% | 94.22% | 99.873% | 4.250 | 59.14% | 1.018× |

Coverage is the fraction of 30,720 exact test neighbors present in the
visited reference partitions. It bounds achievable recall from above.
“Best possible two” chooses the two most useful shards after seeing the
exact answers, under this particular balanced ownership. The adaptive
policy reduced aggregate query-partition visits by 38.7% and 46.9%. The
busiest card will still determine search time. Duplicating 10% of the
references raised the largest index to 1.145× and 1.161× its equal share,
for only a small additional reduction in query visits.

The optional saved graph had 99.94% test recall. Intersecting its correct
neighbors with the routed sets retained 99.87% and 99.81% respectively.
The [single-card CAGRA test](../LOCAL-RESULTS.md) measures actual recall at 1M. Multi-GPU runtime still requires a dedicated test. The
policy adds routing, packing, uploads and merge costs. It is specific to
the fitted centers. Check its coverage on new populations before reuse.
The full screen, overlapping-reference controls and input hashes are in
[routes.json](routes.json).

## Transfer to larger reference sets

We froze the centers, additive offsets and cutoff from the balanced 1M
policy with a 99.9% calibration target. We applied it without refitting to
the 10M prefix and the full 50M file. Every row contributed to the workload
counts. For accuracy we drew new queries without replacement, excluding
the 1M training and evaluation rows and all historical query IDs. Each
new query was compared with every vector in its reference set.

| Reference rows | New queries | Shards | Exact neighbors reachable | Mean visited | Visits saved | Busiest shard, queries |
|---:|---:|---:|---:|---:|---:|---:|
| 10M | 512 | 4 | 15,353 / 15,360 | 2.451 | 38.72% | 66.36% |
| 10M | 512 | 8 | 15,360 / 15,360 | 4.244 | 46.95% | 59.05% |
| 50M | 256 | 4 | 7,677 / 7,680 | 2.452 | 38.71% | 66.38% |
| 50M | 256 | 8 | 7,679 / 7,680 | 4.245 | 46.94% | 59.04% |

The published benchmark bundle supplied a separate 128-query panel for
50M. We verified the input and reference hashes and repeated eight exact
searches, recovering all 240 expected IDs. The routed partitions covered
3,839 of the 3,840 historical neighbors at four shards and 3,838 at eight.
The fresh panels and the historical panel use different queries.

The workload reductions persisted as the reference grew. On eight shards
at 50M, even an oracle visiting only two shards per query could reach just
96.45% of the fresh exact neighbors. Index sizes stayed within 1.8% above
the even share, but the busiest shard still received 59.04% of the queries.
The 10M and 50M checks cover routing alone. See [the measurement record](scale.json)
for the policy hashes, per-shard workloads, query-level standard errors
and the exact tests. Full coverage on a finite sample does not establish
perfect population coverage.

## Reproduce the CPU study

Use the faissR source at `d3b3a0dd4d4251682eaf79233c7a89254ed7a1ed`.
The standalone replay includes the original diagnostic header from this
directory and `nn_cagra_merge.hpp` from faissR. The latter has the same
digest as in the original test. The package needs no patch.
Set FAISSR to the checkout, INPUT to the phase-9 stride-10 float32 fbin
and WORK to a new scratch directory. SAVED is an optional zero-based
row-major int32 rank-30 graph. Omit both --saved flags without it. Use
Python 3 with NumPy 2.2.6. Run here on a little-endian machine.

```sh
set -eu
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python3 -B exact.py "$INPUT" "$WORK" --saved "$SAVED"
python3 -B train.py "$WORK"
OPENBLAS_NUM_THREADS=1 Rscript --vanilla centers.R "$INPUT" "$WORK/train.i32" "$WORK"
python3 -B route.py "$INPUT" "$WORK" --saved "$SAVED" --result "$WORK/routes.json"
python3 -B export.py "$INPUT" "$WORK" "$WORK/routes.json"
echo "0749a28594b078db648805541c7cdaf0fdf3dec880ffe125f540fe1ca08b84ac  $FAISSR/src/nn_cagra_merge.hpp" | sha256sum -c -
echo "8d31b66f60382564ad1d565e6d8e102863910863c0fe85b53dd7d49478a272bd  nn_cagra_adaptive.hpp" | sha256sum -c -
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$FAISSR/src" replay.cpp -o "$WORK/replay"
"$WORK/replay" "$INPUT" "$WORK"
```

The native replay passed all six self-query fixtures for 2, 4 and 8
partitions, including ties, skipped batches, invalid IDs and uneven tails.
The 1M native routing replay recovered 30,698 and 30,681 reachable test
neighbors on 4 and 8 partitions. Address and undefined behavior sanitizers
passed with leak detection disabled because this sandbox traps the process.
The modified translation unit passed the CUDA/cuVS-enabled compiler syntax
check. The GPU launcher was parsed only.

### Scale validation

After exporting the 1M policy, use the same full stride-10 file and work
directory. The driver checks all three prefix hashes and rejects mismatched
centers, policy parameters or historical references. The historical file
is read from its existing location in the companion repository. No GPU or
full saved KNN graph is needed.

```sh
(
    ulimit -v 2883584
    python3 -B check_scale.py "$WORK"
    python3 -B scale.py "$INPUT" "$WORK" "$WORK/scale.json"
)
```

The streaming selector matched an independently sorted distance matrix
with ties, duplicate rows and a partial final block. Both mask widths
matched direct reference calculations. The combined 10M and 50M CPU
audit took 151.65 seconds with three threads and 375 MiB peak process
RSS. These timings cover validation only.

## Scope

The [single-card test](local/README.md) simulates shard selection with real
CAGRA searches. A separate experimental multi-GPU modification did not
advance to performance testing. It is absent from the package and the
Figure 6 study. The files here reproduce the host replay and the
single-card test.
