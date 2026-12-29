# Figure 6 study, resident KNN on one to eight GPUs

This experiment updates the KNN measurements only. It used one allocation per
card count, eight physical CPU cores in total and NVIDIA RTX PRO 6000 Blackwell
Server Edition GPUs. Each call returned all 1.5 billion directed neighbors to
host memory. The clock included construction, transfers, retries, search,
merging, internal checks and assembly. Loading the features and the external
recall audit were outside the clock. No embedding ran in these jobs.

| GPUs | Seconds | Recall@30 (%) | Held-out recall (%) | Peak RSS (GiB) | Peak total VRAM (GiB) | Highest card peak (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 574.233 | 99.4502 | 99.5833 | 118.80 | 48.24 | 48.24 |
| 2 | 375.948 | 99.3200 | 99.6875 | 120.73 | 32.20 | 16.10 |
| 4 | 290.308 | 99.3229 | 99.6354 | 121.02 | 52.04 | 16.10 |
| 8 | 247.722 | 99.3287 | 99.6354 | 121.61 | 104.09 | 16.10 |

The single GPU built one index with 20 NN-descent iterations and used
512-query batches. The other configurations built two indexes of 25 million
rows each, with an initial limit of eight iterations and 4,096-query batches.
The build checks accepted both indexes without a retry at each width.
Additional pairs of GPUs shared the search across different query rows.
The first doubling therefore measures a change in partitioning as well as a
change in hardware. The next two doublings reduced elapsed time by 22.8% and
14.7%. Index construction and copying still took 179.56 seconds on eight cards.
Only two cards built indexes. Each count was timed once.

## Check the published measurements

The [four-row CSV](results-knn/knn.csv) and its
[provenance](results-knn/provenance.json) cover this KNN comparison alone.
The 26 December chart retains its original inputs. Here `run_date` identifies
the study completed on 28 December and `source_date` gives each job's UTC
start date. The hashes identify the measured builds, workers and audits.
The public runner below consolidates those workers.

The three time components are construction including upload and copies,
search including merging and internal checks, and the remaining call time.
`search_only_s` is part of the search component. The single-card run has
no comparable separate search timer. Peak SSD includes the staged input.
Process reads and writes include the timing record. Transfer bytes estimate
explicit payloads and exclude internal index traffic and protocol overhead.
GPU activity is the average across devices and samples during the call.

The hit counts cover 64 screening, 64 held-out and 1,024 independent
queries, each with 30 exact neighbors. Recall is a fraction in the CSV and
a percentage above. Run `python3 -B test-knn-summary.py` here to verify the
checksums, reference identities, stage totals, recall and table values
without a GPU. The check uses the published summaries only.

## Source and build

Use separate checkouts of [faissR df01b74](https://github.com/tkcaccia/faissR/commit/df01b7461b330e65f4f6ef93d0f81ee338c6243a)
and [fastEmbedR 26a3e25](https://github.com/tkcaccia/fastEmbedR/commit/26a3e25ca6db596c99957d19c957a363a9ddf5e0).
Install faissR first and install fastEmbedR from its checkout with R CMD
INSTALL. Resolving the latter's historical Remotes field automatically can
select an older faissR commit. The original Linux build used R 4.6.1, float
0.3-4, Rcpp 1.1.2, jsonlite 2.0.0, CUDA 12.9, cuVS 26.06.00 and NCCL 2.30.7.1.
The two source trees have Git IDs 8095036f16f67092666e50780245bd2959d63466
and 704c524c024942aa1d97c8920db8710f33809817, respectively.

Begin in this directory. Set FAISSR_SRC and FASTEMBEDR_SRC to the two clean
checkouts and install all other R dependencies first. Set CUDA_HOME,
CUVS_HOME and NCCL_HOME for the target system. Both packages require sm_120
support for these cards. Use a clean R library and the bundled CPU Faiss.

```bash
set -euo pipefail
test "$(git -C "$FAISSR_SRC" rev-parse HEAD)" = df01b7461b330e65f4f6ef93d0f81ee338c6243a
test "$(git -C "$FASTEMBEDR_SRC" rev-parse HEAD)" = 26a3e25ca6db596c99957d19c957a363a9ddf5e0
test -z "$(git -C "$FAISSR_SRC" status --porcelain)"
test -z "$(git -C "$FASTEMBEDR_SRC" status --porcelain)"
unset FAISS_HOME FAISSR_CUVS_CAGRA_NN_DESCENT_NITER
export FAISSR_REQUIRE_FAISS=1 FAISSR_FAISS_SOURCE=bundled
export FAISSR_USE_CUDA=1 FAISSR_REQUIRE_CUDA=1 FAISSR_CUDA_ARCH=120
export FAISSR_USE_CUVS=1 FAISSR_REQUIRE_CUVS=1 FAISSR_USE_CUVS_COMPACT=1
export FAISSR_CUDA_PTX_ARCH=none
export FASTEMBEDR_USE_CUDA=1 FASTEMBEDR_REQUIRE_CUDA=1 FASTEMBEDR_CUDA_ARCH=120
export FASTEMBEDR_USE_NCCL=1 FASTEMBEDR_USE_ORDERED_SPECTRAL=1 FASTEMBEDR_USE_PACKED_TSNE=0
R CMD INSTALL --preclean "$FAISSR_SRC"
R CMD INSTALL --preclean "$FASTEMBEDR_SRC"
bash build-validator.sh "$VALIDATOR"
```

## Prepare the common inputs once

Use private working directories. Set VALIDATOR to a new absolute shared
library path, WORK to the common input directory, META to the preparation
directory and GOLD to a new absolute reference-file path. See the
[input instructions](README.md#reproduction) for the 100M stride-ten fbin
source. The first 50 million rows are the original zero-based rows
9, 19, …, 499,999,999. Use NumPy and SciPy for the independent CPU reference.

```bash
python3 -B inputs.py prepare "$SOURCE_FBIN" "$WORK" "$META"
python3 -B knn-reference.py "$WORK" "$GOLD"
```

The [reference builder](knn-reference.py) checks the identities of the
original 128 queries and 2,000 evaluation rows. It derives 1,024 additional
queries, excluding both sets. Every query searches the entire 50M reference.
The CPU scan retains the top 40, refines their squared distances using
integer arithmetic on the stored float32 values and verifies the cutoff.
Equal distances are ordered by ascending row ID. Query and reference hashes
must match the original study. Keep GOLD and GOLD.queries as a pair. This
independent, potentially long reference calculation is shared by all counts.

## Measure one allocation

Use a fresh, otherwise idle machine with exactly CARDS GPUs visible to
nvidia-smi, where CARDS is 1, 2, 4 or 8. Set OUT to a different new absolute
directory for each run. Keep the three input paths and the validator fixed.
The [R worker](knn-scaling.R) has no provisioning or submission code.

```bash
set -euo pipefail
umask 077
mkdir "$OUT"
here=$PWD
mkdir "$OUT/records"
nvidia-smi topo -m > "$OUT/records/topology.txt"
cores=$(cd "$OUT" && python3 -B "$here/cpu_binding.py" "$CARDS")
unset FAISSR_CUVS_CAGRA_NN_DESCENT_NITER
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B ../compute-qualification/monitor.py --cards "$CARDS" --timeout 1800 \
  --out "$OUT/monitor" --scratch "$OUT/fit" -- taskset --cpu-list "$cores" \
  Rscript --vanilla knn-scaling.R "$WORK" "$GOLD" "$OUT/fit" "$CARDS" "$VALIDATOR"
```

Use the public call duration in fit/knn.json. The process I/O delta including
the receipt is in fit/knn-quality.json. Inspect monitor/resource-audit.json
for sampled peak worker RSS, simultaneous aggregate and individual GPU memory,
GPU activity, exit status and any remaining contexts. The scratch monitor
covers the new fit directory. Count the 19.2 GB common staged input separately.
GPU memory is sampled across devices at the same instant for the total peak.
Adding separate peaks can overstate that peak.

The [native checker](validate-knn.cpp) scans every output row for valid IDs,
self hits, duplicates and sorted finite distances. The R checks recompute
distances on the original 128 queries plus 2,000 evaluation rows and separately
on all 1,152 recall queries. The two sets share 128 rows. Each recall score is
the fraction of exact neighbor IDs recovered. The 128 original queries split
into odd and even positions in sorted order for screening and holdout. Report
both halves, their combined value, the 1,024 additional queries and the overall
score over 1,152 rows. Require each to exceed 0.99 and every query to have a
match. The worker checks that the multi-GPU search pilot and its internal
checks exclude these queries. Inspect and record any retry before comparing
times. The published code consolidates the four original workers into a
single entry point. The two CPU-only tests check the reference calculation,
dispatch, exclusions and decision rules without a CUDA allocation.

```bash
python3 -B test-knn-reference.py
Rscript --vanilla test-knn-scaling.R
```
