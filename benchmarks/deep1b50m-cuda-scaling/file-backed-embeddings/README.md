# Figure 6. File-backed t-SNE and fuzzy UMAP

Use one saved graph, with 30 distinct non-self neighbors per row, for
all fits. Each method starts independently. Neither worker builds KNN.
The [published curves](../../../manuscript/jss/replication/figure6-current/README.md)
contain one fit per method on 1, 2, 4 and 8 RTX PRO 6000 Blackwell GPUs.

## What the scripts reproduce

The [source records](../../../manuscript/jss/replication/figure6-current/source-locks.csv)
identify the file-backed builds. The faissR tree is public. The exact
fastEmbedR development tree `25c2bc208b107124d61025dc126bfd718722625c`
was unavailable in public history at the audit. The commands below
repeat the protocol using the public revisions in the
[installation instructions](../file-backed-knn/README.md#build-and-prepare-once).
Keep new measurements separate. Even when layouts agree, the runtime
can differ. An exact source replay requires the missing patch.

Before scanning the inputs, each worker checks the installed versions and
commit IDs against [the file-backed pins](../file-backed-knn/replay-pins.csv).
It checks the identities and native library hashes again after the fit.
Use the same installation throughout. The checks run outside the timer.

Use an isolated CUDA and NCCL installation with R packages digest,
float and jsonlite. The auxiliary scripts require NumPy and SciPy.
Record both source commits, build options and the GPU driver. Run these
small checks from this directory without reserving GPUs.

```bash
Rscript --vanilla test-tsne.R
Rscript --vanilla test-umap.R
```

The tests cover input order, binary conversion, timing boundaries and
device participation using synthetic inputs and simulated GPU replies.

## Prepare a single graph

Reuse the [staged input and trusted graph](../resident-current/tsne-scaling.md#prepare-once).
Set `GRAPH` to a new absolute directory. Run the exporter on a machine
that can hold the 12 GB R object plus conversion buffers. The exporter
works in blocks and writes each row in neighbor order. Keep its JSON
manifest with the 6 GB one-based uint32 ID file and 6 GB float32
Euclidean distance file. Export and verification are outside fit times.

```bash
Rscript --vanilla export-fixed.R "$FER_FIGURE6_GRAPH_RDS" \
  "$FER_FIGURE6_GRAPH_SHA256" "$GRAPH"
```

The manifest reports whether both file digests match the historical
graph. A different graph defines a new series. The separate timed
KNN searches in Figure 6 did not supply these inputs. The workers read
the staged 50M feature payload or a 50M fbin with its eight-byte header.
The UMAP worker verifies the feature digest for provenance and passes
only the saved graph to the estimator.

## Measure one fit

Use a fresh Linux process, the same eight host cores and a new private
absolute output path `OUT` for each fit. Set `METHOD` to `tsne` or
`umap`, `CARDS` to 1, 2, 4 or 8 and `CORES` to a comma-separated list
of eight permitted physical cores. Expose precisely the allocated GPUs
to both CUDA and the monitor. Stage the features and graph on local
storage before starting the clock. For a copy of the staged input, use
a fresh local `META` directory for the preflight record.

```bash
set -euo pipefail
umask 077
python3 -B ../resident-current/inputs.py preflight "$WORK" "$META"
case "$METHOD" in tsne|umap) ;; *) exit 2 ;; esac
mkdir "$OUT"
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi topo -m > "$OUT/topology.txt"
nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits > "$OUT/idle.csv"
python3 -B ../compute-qualification/monitor.py --cards "$CARDS" --timeout 7200 \
  --out "$OUT/monitor" --scratch "$OUT/fit" -- taskset --cpu-list "$CORES" \
  Rscript --vanilla "$METHOD.R" "$WORK/input.f32" "$GRAPH/knn.indices.u32" \
  "$GRAPH/knn.distances.f32" "$CARDS" "$OUT/fit"
test -s "$OUT/fit/fit.json"
python3 -B ../resident-current/inputs.py score "$WORK" "$META" "$METHOD" \
  "$OUT/fit/xy.f32" --saved-graph-ids "$GRAPH/knn.indices.u32" \
  --output "$OUT/quality.json"
```

The scoring step runs outside the fit timer. It checks the graph and
layout digests against `fit.json`. In `quality.json`, `full_layout.total_hits`
gives `exact128_links` out of 3,840 links and `saved_graph.total_hits`
gives `saved_graph_links_2000` out of 60,000. Both searches use all
50 million output rows, excluding each query itself. The second uses
the original graph before any neighbor repair, including for t-SNE.
The separate `metrics` scores rank neighbors within the 2,000-row panel.

[t-SNE](tsne.R) includes duplicate repair with two slots, fresh CUDA
PCA, 250 exaggerated and 500 ordinary iterations with perplexity 30,
checkpoints and output. [UMAP](umap.R) receives the unmodified graph.
It builds the reciprocal fuzzy graph, computes a 50-step spectral start
on the first GPU and runs 200 epochs with minimum distance 0.1 and five
negative samples. It uses the coordinated optimizer at every width.
Both use seed 42 and verify the initial and final coordinates.

Use `wall_s` in `fit/fit.json` for elapsed time. Check for exit code
zero, empty remaining contexts and nonempty samples in
`monitor/resource-audit.json`. Sampled RAM covers the marked fit.
The process high-water mark also includes graph import. Check both
against 12.8 GiB. For each GPU compare the sampled peak above idle with
4.625 GiB of workspace plus 1.5 GiB of context allowance. The total
VRAM peak is the largest simultaneous sum. Use measured peaks for
comparisons. Estimates describe the planner. Sampling can miss short
peaks. The 50M memory limits model restricted capacity and cannot
establish performance on one billion rows.
