# Figure 6. Resident t-SNE from a fixed neighbor graph

## Install the resident t-SNE build

The [Figure 6 source records](../../../manuscript/jss/replication/figure6-current/source-locks.csv)
identify the two public commits used for this curve,
[faissR 2eb68be](https://github.com/tkcaccia/faissR/commit/2eb68be53dc4587628d855b6e2f66df5c5889a35)
and [fastEmbedR 1970e1b](https://github.com/tkcaccia/fastEmbedR/commit/1970e1b535da009d7b4e7939ca3467902502ac65).
The file-backed replay uses different revisions. From `resident-current`,
set `FAISSR_SRC` and `FASTEMBEDR_SRC` to local Git clones containing the
resident commits. Set `CUDA_HOME`, `CUVS_HOME` and `NCCL_HOME` to the Linux
installation roots. Use R 4.6.0 or later and install the R dependencies,
including digest, float and jsonlite. The monitor and scoring scripts need
Python 3, NumPy and SciPy.

The following commands verify each Git tree, stage the sources and install
faissR before fastEmbedR in an isolated library. Resolving the historical
`Remotes` field automatically would select a different faissR commit.

```bash
set -euo pipefail
stage=$(mktemp -d)
mkdir "$stage/lib"
export R_LIBS="$stage/lib${R_LIBS:+:$R_LIBS}"
unset FAISS_HOME
export FAISSR_REQUIRE_FAISS=1 FAISSR_FAISS_SOURCE=bundled
export FAISSR_USE_CUDA=1 FAISSR_REQUIRE_CUDA=1 FAISSR_CUDA_ARCH=120
export FAISSR_CUDA_PTX_ARCH=none FAISSR_USE_CUVS=1 FAISSR_REQUIRE_CUVS=1
export FAISSR_USE_CUVS_COMPACT=1
export FASTEMBEDR_USE_CUDA=1 FASTEMBEDR_REQUIRE_CUDA=1 FASTEMBEDR_CUDA_ARCH=120
export FASTEMBEDR_USE_NCCL=1
Rscript --vanilla tsne-builds.R > "$stage/sources.csv"
while IFS=, read -r package revision tree; do
    case "$package" in
        faissR) src=$FAISSR_SRC ;;
        fastEmbedR) src=$FASTEMBEDR_SRC ;;
        *) exit 1 ;;
    esac
    test "$(git -C "$src" rev-parse "$revision^{tree}")" = "$tree"
    mkdir "$stage/$package"
    git -C "$src" archive "$revision" | tar -xf - -C "$stage/$package"
    sed -i "1a RemoteSha: $revision" "$stage/$package/DESCRIPTION"
    R CMD INSTALL -l "$stage/lib" "$stage/$package" </dev/null
done < "$stage/sources.csv"
Rscript --vanilla -e 'source("figure6-tsne.R"); print(check_tsne_builds())'
```

Keep this `R_LIBS` on the worker. Before fitting, the worker verifies the
installed revisions and saves both native library hashes in
`fit/embedding-graph.json`. It checks them again after the fit, outside the
timer. Different compilers may produce different binaries from the same
source.

## Prepare once

From this directory, follow the [input instructions](README.md#reproduction)
and [pin the saved graph](README.md#matched-graph-for-scaling-tests).
Set absolute paths for the 100M stride-ten input `SOURCE_FBIN`, the staged
features `WORK`, the input records `META` and a new validator file
`VALIDATOR`. Skip the first command if the stage already exists.

```bash
python3 -B inputs.py prepare "$SOURCE_FBIN" "$WORK" "$META"
python3 -B inputs.py preflight "$WORK" "$META"
bash build-validator.sh "$VALIDATOR"
Rscript --vanilla test-figure6-tsne.R
```

To reuse staged data on a different machine, copy `input.f32`,
`audit-rows.csv` and `evaluation-rows.csv` into `WORK`. Use a fresh local
`META` directory on that machine. Skip `prepare` and run `preflight`
before fitting. It checks the complete 19.2 GB feature digest and both
panels, then records local file identities. Keep those files unchanged
through scoring. Subsequent checks reuse the local receipt. A receipt
from a different filesystem cannot establish the identity of a copy.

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
