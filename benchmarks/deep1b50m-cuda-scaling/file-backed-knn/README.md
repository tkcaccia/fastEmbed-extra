# Figure 6. File-backed KNN on one to eight GPUs

The [four measurements](../../../manuscript/jss/replication/figure6-current/figure6.csv)
are the rows with operation `knn` and storage `file-backed`. Each used one
self-search on 50 million 96-dimensional float32 vectors. The timed
`fastEmbedR::precompute_knn()` call includes faissR index construction,
search, reranking, merging and writing the graph. It excludes input staging,
the independent graph audit and all embedding work.

## Scope of replication

The [source record](../../../manuscript/jss/replication/figure6-current/source-locks.csv)
identifies the builds used for the published values. The faissR replay commit
matches the measured tree. The fastEmbedR worker used a development tree
(`25c2bc208b107124d61025dc126bfd718722625c`) without an exact public
commit. This protocol uses a public snapshot with the same R dispatch for
this KNN call. The complete fastEmbedR source differs, including changes
to the embedding code. Use these instructions to run the KNN protocol,
and the [offline replay](../../../manuscript/jss/replication/figure6-current/README.md)
to reproduce the published figure. New timings and graphs belong in
separate output directories. Approximate graph construction can vary.

## Build and prepare once

Use a fresh Linux environment on RTX PRO 6000 Blackwell hardware with
R, the packages' R dependencies, the R package digest, CUDA, cuVS, NCCL,
Python 3, NumPy and SciPy. Start in this directory. Set `FAISSR_SRC`
and `FASTEMBEDR_SRC` to clean checkouts of
[faissR](https://github.com/tkcaccia/faissR) and
[fastEmbedR](https://github.com/tkcaccia/fastEmbedR) at the commits
listed in [replay-pins.csv](replay-pins.csv).
Set `CUDA_HOME`, `CUVS_HOME` and `NCCL_HOME` to the installation roots.
Install faissR first via `R CMD INSTALL`. Automatic resolution of the
historical fastEmbedR Remotes field would select another faissR revision.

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
export FASTEMBEDR_USE_NCCL=1 FASTEMBEDR_USE_ORDERED_SPECTRAL=1 FASTEMBEDR_USE_PACKED_TSNE=0
while IFS=, read -r package version revision; do
    case "$package" in
        faissR) src=$FAISSR_SRC ;;
        fastEmbedR) src=$FASTEMBEDR_SRC ;;
        *) exit 1 ;;
    esac
    test "$(git -C "$src" rev-parse HEAD)" = "$revision"
    mkdir "$stage/$package"
    git -C "$src" archive "$revision" | tar -xf - -C "$stage/$package"
    desc="$stage/$package/DESCRIPTION"
    grep -Fxq "Version: $version" "$desc"
    sed -i "1a RemoteSha: $revision" "$desc"
    R CMD INSTALL -l "$stage/lib" "$stage/$package" </dev/null
done < <(tail -n +2 replay-pins.csv)
Rscript --vanilla -e 'library(faissR); library(fastEmbedR)
source("../file-backed-embeddings/export-fixed.R", chdir = TRUE)
source("file-backed-knn.R")
print(fixed_builds())'
```

Keep the same library on the worker. The build reads the two commits in
[replay-pins.csv](replay-pins.csv) directly from Git. It adds the commit
identifier to each staged DESCRIPTION before installation. The original
checkouts stay untouched. The worker rejects different revisions before
the timed call and hashes the two loaded native libraries before and after
it. A hash identifies a particular binary. Different compilers can produce
different hashes from the same source. New receipts identify this protocol
replay separately from the historical measurements.

Set `SOURCE_FBIN` to the
[100M stride-ten input](../resident-current/README.md#reproduction).
Use absolute paths for the feature directory `WORK` and input record
directory `META`. If the resident comparison already prepared this pair,
reuse it. Otherwise run this command once.

```bash
python3 -B ../resident-current/inputs.py prepare "$SOURCE_FBIN" "$WORK" "$META"
```

Preparation verifies the first 50 million rows against the published
SHA-256 digest and stages 19.2 GB of row-major data. The exact 128-query
reference is included in the repository. It does not require another fit.

## Measure one allocation

If you copied the staged inputs, use a fresh local `META` directory.
The [preflight](../resident-current/tsne-scaling.md#prepare-once) checks
the feature digest and both query panels before the fit.

Set `CARDS` to 1, 2, 4 or 8. Each allocation needs exactly that many
otherwise idle GPUs visible to both CUDA and nvidia-smi. Set `OUT` to a
new absolute path on local storage. Allow 144 GiB for scratch in addition
to the staged input. Each completed rank-30 graph contains two 6 GB files.
The host budget is 12.8 GiB per process. Each card has 4.625 GiB of
working memory and a separate 1.5 GiB context allowance.

```bash
set -euo pipefail
umask 077
python3 -B ../resident-current/inputs.py preflight "$WORK" "$META"
mkdir "$OUT"
mkdir "$OUT/records"
here=$PWD
nvidia-smi topo -m > "$OUT/records/topology.txt"
nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits > "$OUT/records/idle.csv"
cores=$(cd "$OUT" && python3 -B "$here/../resident-current/cpu_binding.py" "$CARDS")
unset FAISSR_CUVS_CAGRA_NN_DESCENT_NITER FAISSR_CUVS_CAGRA_BATCH_SIZE
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B ../compute-qualification/monitor.py --cards "$CARDS" --timeout 7200 \
    --out "$OUT/monitor" --scratch "$OUT/fit" -- taskset --cpu-list "$cores" \
    Rscript --vanilla file-backed-knn.R "$WORK" "$OUT/fit" "$CARDS"
python3 -B audit.py "$WORK" "$META" "$OUT"
```

The [R worker](file-backed-knn.R) checks the selected settings, GPU
count, route, output lengths and peak process RAM. The monitor samples GPU
and scratch use and checks for remaining GPU contexts. The [audit](audit.py)
checks the measured limits after the fit. Total VRAM uses the largest
simultaneous sum. The per-card guard uses the increase over idle. GPU
memory and disk space are sampled and can miss short peaks.

Use `fit/knn.json` for elapsed seconds, stage measurements and process I/O.
Stages can overlap. Use `records/knn-audit.json` for resource peaks, file hashes and quality.
Figure 6 uses the largest process RAM sample inside the timed call
(`ram_gib`). The Linux process high-water mark (`process_high_water_gib`)
covers the lifetime of the worker through the fit. These measurements can
differ because their observation intervals and sampling methods differ.
The audit checks both against the host limit.

The audit checks all 1.5 billion directed entries for valid, distinct
non-self IDs and sorted finite nonnegative distances. It recomputes
Euclidean distances for the 128 queries and 2,000 additional rows.
Recall is the fraction of the exact 30 neighbors recovered. After sorting
query IDs, odd positions form the screen and even positions the holdout.
Each half and the full panel must exceed 0.99 recall. Every query must
recover at least one neighbor. Check the exit status of both steps before
including a measurement.

## Test without GPUs

```bash
Rscript --vanilla test-file-backed-knn.R
python3 -B test_audit.py
```

The tests exercise dispatch, invalid data, partial final blocks, recall,
memory accounting and rejection of incomplete graphs. They use small
fixtures and make no performance claims.

## Check exact duplicates across two saved graphs

An exact-query sample may miss rare groups of identical rows. After both
ordinary graph audits succeed, run this optional CPU check outside the
timed fits. Set `CONTROL` and `CANDIDATE` to the two output directories.
Both graphs must use the same input in the same row order. The checker
reads the two saved graphs without changing either one.

```bash
checkdir=$(mktemp -d)
g++ -O3 -std=c++20 duplicate-links.cpp -o "$checkdir/duplicate-links"
python3 -B test_duplicate_links.py "$checkdir/duplicate-links"
"$checkdir/duplicate-links" "$WORK/input.f32" "$CONTROL/fit" "$CANDIDATE/fit" \
    > "$checkdir/duplicate-links.json"
```

This audit covers the 96-variable, rank-30 Deep1B protocol up to 50M rows.
It accepts a headerless float32 matrix or the same rows with an eight-byte
fbin header. It needs two passes over the input, one pass over each graph
and about 1 GiB of RAM on the 50M study input. The checker groups candidate
matches by fingerprint, then confirms equality of all 96 features. A
collision or inconsistent zero-distance label stops the check.

For a duplicate group of size *m*, each row can recover at most
min(30, *m* − 1) distinct non-self matches. Any valid choice among tied
observations counts. The report separates rows missing any of these
matches from rows missing every match. A difference in the number of
matches between independent approximate fits cannot identify its cause.
This check supplements recall against exact queries.
