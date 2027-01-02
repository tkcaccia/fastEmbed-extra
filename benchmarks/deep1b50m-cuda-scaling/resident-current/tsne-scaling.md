# Figure 6. Resident t-SNE from a fixed neighbor graph

This study used the two package trees identified by the
[resident t-SNE source records](../../../manuscript/jss/replication/figure6-current/source-locks.csv).
Use the [CUDA installation instructions](../file-backed-knn/README.md#build-and-prepare-once)
in an isolated library. In place of the two KNN revisions, check out
[faissR 2eb68be](https://github.com/tkcaccia/faissR/commit/2eb68be53dc4587628d855b6e2f66df5c5889a35)
and [fastEmbedR 1970e1b](https://github.com/tkcaccia/fastEmbedR/commit/1970e1b535da009d7b4e7939ca3467902502ac65).
Install faissR first. Neither package needs Python. The external monitor
and scoring scripts use Python 3 with NumPy and SciPy.

## Prepare once

From this directory, follow the [input instructions](README.md#reproduction)
and [pin the saved graph](README.md#matched-graph-for-scaling-tests).
Set absolute paths for the 100M stride-ten input `SOURCE_FBIN`, the staged
features `WORK`, the input records `META` and a new validator file
`VALIDATOR`. Skip the first command if the stage already exists.

```bash
python3 -B inputs.py prepare "$SOURCE_FBIN" "$WORK" "$META"
bash build-validator.sh "$VALIDATOR"
Rscript --vanilla test-figure6-tsne.R
```

The test checks the call and PCA records with simulated replies. The
[worker](figure6-tsne.R) requires the trusted uncompressed graph RDS
and its independently recorded digest in `FER_FIGURE6_GRAPH_RDS`
and `FER_FIGURE6_GRAPH_SHA256`. A newly calculated graph constitutes
a new series. Reuse it at every width. Keep the original query order
and do not use a graph that has already undergone neighbor repair.

## Time one fit

Use a new process, an empty CUDA compilation cache and a new private
absolute output path `OUT` for each fit. Set `CARDS` to 1, 2, 4 or 8.
Make exactly those cards visible to both CUDA and the monitor. For the
paired runs reserve one eight-card machine and isolate each subset,
including NVML visibility. Keep the same eight physical host cores and
first four GPU identities throughout. Record device UUIDs and topology.

```bash
set -euo pipefail
umask 077
mkdir "$OUT"
mkdir "$OUT/cache"
export CUDA_CACHE_PATH="$OUT/cache"
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi topo -m > "$OUT/topology.txt"
python3 -B ../compute-qualification/monitor.py --cards "$CARDS" --timeout 7200 \
  --out "$OUT/monitor" --scratch "$OUT/fit" -- taskset --cpu-list "$CORES" \
  Rscript --vanilla figure6-tsne.R "$WORK" "$OUT/fit" "$CARDS" "$VALIDATOR"
test -s "$OUT/fit/complete.json"
python3 -B inputs.py score "$WORK" "$META" tsne "$OUT/fit/xy.f32" \
  --output "$OUT/quality.json"
```

Set `CORES` to a comma-separated list of eight permitted physical cores.
The worker checks all neighbor rows, both exact-query recall scores
and 63,840 distances before timing. It includes supplied-graph handling,
repair, CUDA PCA, affinity calculation, 250 exaggerated and 500 ordinary
iterations, and return of the layout. KNN search, input staging,
coordinate export and quality scoring are outside the public call.
Use `seconds` from `fit/tsne.json`. Confirm a successful exit and no
remaining GPU contexts in `monitor/resource-audit.json`.

| GPUs | Observed times in seconds | Reported seconds |
|---:|---:|---:|
| 1 | 68.204 | 68.204 |
| 2 | 47.486 | 47.486 |
| 4 | 41.757, 42.341 | 42.049 |
| 8 | 40.888, 41.196 | 41.042 |

The four paired fits ran in the order 4, 8, 8, 4. The figure uses
median time and the largest observed memory peaks at each width.
A 1.007 s difference between medians on one host gives limited evidence
about scaling on other machines. On one card the package runs native
CUDA PCA. With multiple cards, the worker checks that each GPU handles
the same number of rows and receives the common starting layout.

The original runs used a shared input image and extra instrumentation.
This portable worker imports the graph and features into its R process.
Its memory accounting can therefore differ. Keep measured peaks and
scores with the new run. Use the [offline replay](../../../manuscript/jss/replication/figure6-current/README.md)
to reproduce the published panels.
