# Two-partition CAGRA search

Two spatial indexes were searched **sequentially on one RTX 5060 Ti**.
The 1M experiment compares the same two indexes with and without selective
queries. Each cutoff policy had its own index builds. The comparison measures
query work saved within each pair and cannot establish two-GPU scaling.

| Cutoff | Queries to each index | Build (s) | Search both (s) | Routed search (s) | Held-out hits, both | Held-out hits, routed |
|---|---:|---:|---:|---:|---:|---:|
| Shared | 840,061 / 667,201 | 13.980 | 28.539 | 20.874 | 30,713 | 30,626 |
| Per partition | 770,370 / 723,051 | 13.496 | 27.921 | 20.247 | 30,715 | 30,626 |

Every row was queried. Recall@30 used 1,024 held-out queries and 30,720
exact neighbors. Both routed searches recovered 99.694% and agreed with
the corresponding masked replay on all final panel IDs. Search time sums
the calls, including query reads, transfers and result conversion. Adding
construction gives 1.220× and 1.227× respectively. These ratios exclude
center fitting, mask computation (1.730 and 1.592 s), packing, final merge
and graph writes. We merged only the evaluation panel.

Both rules used the same disjoint 65,536-row training sample to fit the
centers and balance reference ownership. Only the first 512 evaluation
queries determined the cutoffs. A shared cutoff retains at least 99.9% of
their exact neighbors. The alternative divides the allowance of 15 missed
edges between partitions, minimizing the larger training query count and
then the total. Both include ties. Calibration applies to **reachability**.
The approximate index can miss neighbors even within a visited partition.

| Frozen policy | 10M reachable / 15,360 | 50M reachable / 7,680 | 50M busiest partition | 50M visits saved |
|---|---:|---:|---:|---:|
| Shared | 15,336 | 7,679 | 84.02% | 24.66% |
| Per partition | 15,347 | 7,676 | 77.03% | 25.39% |

The CPU transfer check used 512 new queries at 10M and 256 at 50M,
each searched against the full reference. The two cutoffs reduced the load
on the busier partition at the cost of three reachable neighbors at 50M.
These are coverage bounds, independent of CUDA search accuracy.

## Reproduce

Use the [parent instructions](README.md) for the input, pinned faissR
source, NumPy and thread settings. Set WORK to a new location on local
storage. The first two commands can be skipped if that exact panel and
training sample already exist. The two-partition option uses NN-descent
with degrees 32 and 64, 20 iterations, queue 384, width 4 and batches of
4,096. The [four-partition benchmark](local/README.md) keeps its own
settings and default invocation. The local GPU step needs CUDA-enabled
faissR, one visible GPU, and R build tools. Run from this directory.

```sh
set -eu
python3 -B exact.py "$INPUT" "$WORK"
python3 -B train.py "$WORK"
OPENBLAS_NUM_THREADS=1 Rscript --vanilla centers.R "$INPUT" "$WORK/train.i32" "$WORK" --two
python3 -B check_two.py
for mode in shared balanced; do
    RUN="$WORK/$mode"
    python3 -B two.py "$INPUT" "$WORK" "$mode"
    python3 -B scale.py "$INPUT" "$WORK" "$RUN/scale-two.json" --two "$mode"
    cp local/validate.c "$RUN/streams/"
    (cd "$RUN/streams" && R CMD SHLIB validate.c)
    Rscript --vanilla local/full.R "$RUN" "$RUN/ref" "$RUN/streams" "$RUN/results.rds" --two
    Rscript --vanilla local/audit.R "$RUN/results.rds" "$RUN" --two > "$RUN/audited.log"
done
```

The CPU-only policy test needs just NumPy. The scale audit verifies the
saved policy digest, historical exact panel and data hashes without
retraining. Each run writes summaries to route2.json, scale-two.json and
audited.log. Keep the panel IDs and result files private. The ref and
streams directories contain feature vectors and can be discarded after
the independent audit.
