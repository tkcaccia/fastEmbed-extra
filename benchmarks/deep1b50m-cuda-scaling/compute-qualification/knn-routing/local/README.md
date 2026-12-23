# Isolating adaptive routing with one CUDA device

The benchmark tests four logical shards of the first 1,000,000 Deep1B
stride-10 phase-9 rows. For each shard it builds a real cuVS CAGRA index
through faissR and searches that same index twice. The all-shard route
searches every shard. The adaptive route physically skips the rows that
the native routing policy omitted. Both routes use the same partition
ownership. The all-shard control is still approximate nearest-neighbor
search. Recall uses exact neighbors computed over all million references.

Use the instructions in the parent folder to prepare the frozen policy
and the `q.i32` and `gold.i32` query panel. Set WORK to that directory,
FAISSR to the unmodified source listed in the parent directory, INPUT to the same fbin, and RUN to a fresh
directory on a local SSD. Use a CUDA-enabled faissR installation in
R_LIBS and a single available card. The CAGRA functions used here are
existing faissR interfaces. The parent directory supplies the diagnostic
routing header for the standalone host helper. No multi-GPU launch or
change to a production package is required.

```sh
set -eu
mkdir "$RUN" "$RUN/ref"
g++ -std=c++17 -O2 -I.. -I"$FAISSR/src" route.cpp -o "$RUN/route"
"$RUN/route" "$INPUT" "$WORK" "$RUN/ref"
python3 -B verify.py "$INPUT" "$WORK" "$RUN/ref"
python3 -B pack.py "$INPUT" "$RUN/ref" "$RUN/streams"
# Stage the same 1M float32 rows on the same device as the masked queries.
dd if="$INPUT" of="$RUN/streams/all.queries" bs=3840000 skip=8 \
    iflag=skip_bytes,fullblock count=100 conv=excl
python3 -B audit_streams.py "$INPUT" "$RUN/ref" "$RUN/streams"
cp validate.c "$RUN/streams/"
(cd "$RUN/streams" && R CMD SHLIB validate.c)
# These are two separate experiments. Each builds the four indexes once.
Rscript --vanilla search.R "$WORK" "$RUN/ref" "$RUN/panel.rds"
Rscript --vanilla audit.R "$RUN/panel.rds" "$WORK"
Rscript --vanilla full.R "$WORK" "$RUN/ref" "$RUN/streams" "$RUN/full.rds"
Rscript --vanilla audit.R "$RUN/full.rds" "$WORK"
```

Use a fresh directory because the staging helper writes scratch files.
The packed references and query streams take about 1.6 GiB in total.
Keep the RDS results and timing records, then release the two scratch
directories. These files contain original feature vectors and should
never be published.

## What is measured

The API requests 30 neighbors and returns 31 per external query to
accommodate self matches. Each index uses NN-descent for 20 iterations,
degree 64, intermediate degree 128, search width 4 and queue 384. The
query buffer holds 4,096 rows with an 8 GiB budget. Query order alternates
by shard to reduce warm-up bias. The two routes share the same index
within each experiment. Index builds are independent across experiments.

The panel uses 512 screening queries and 1,024 held-out queries.
The full variant sends every row through the selected shards in its
original 4,096-row block. It validates all returned candidate IDs,
distances and counts, and retains the same panel for the final merge.
The query-only timer includes packed input reads, CUDA transfers, cuVS
search, transfer of candidates and the faissR return conversion. The
second timer includes candidate checks and panel extraction. No timing
includes a full million-row final graph merge. The native file API gives
Euclidean distances, which are ordered with global ID as a tie breaker.
The production multi-GPU merge works on squared distances, so ties at
float32 rounding boundaries can differ.

The coordinator drops the query's global ID, orders candidates by
distance and global ID and retains 30 distinct neighbors. A third arm
applies the mask to the all-shard candidates. This isolates index error
from changed query batching. The result records both quality gates before
stopping if either score is at or below 0.99. The all-query trial still
checks recall only on the fixed panel. It cannot establish multi-GPU
scaling, end-to-end fit speed or exact recall for unexamined rows.
