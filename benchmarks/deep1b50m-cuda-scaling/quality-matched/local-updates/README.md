# UMAP updates between GPU exchanges

This is a standalone, resident 2D optimizer diagnostic. It leaves the R
package, its defaults and Figure 6 unchanged. It measures whether a smaller
number of global coordinate exchanges can retain the neighborhood quality
seen with four synchronized updates per epoch.

| Arm for seed 42 | Tag | Parts per epoch | Exchanges per epoch |
| --- | --- | ---: | ---: |
| `42:1` | tile1-42 | 1 | 1 |
| `42:4` | tile4-42 | 4 | 4 |
| `42:4:1` | local4b1-42 | 4 | 1 |
| `42:4:2` | local4b2-42 | 4 | 2 |

Each paired record contributes both directed edges. Within a block, every
part uses the original contiguous interval and the same production kernels
for edge sampling, negative draws, learning rate and fixed-point addition.
The epoch visits every pair once across the parts. All arms reuse the same
initial layout and graph. The optimizer clock covers 200 epochs.

Between exchanges each GPU applies the contributions it has computed to its
own coordinate range, then clears only that part of its delta buffer. It
retains all changes for other ranges until the next reduce-scatter. The
owning GPU then applies the pending sum and all GPUs gather the new layout.
Remote coordinates can therefore be stale for up to three parts. The order
of rounding and clipping can also change. Only the two fully synchronized
controls must be identical across GPU counts. On one card both local variants
must be byte-identical to the four-update control. On multiple cards compare
them by quality and performance.

The `owner` placement prioritizes blocks whose endpoint tiles intersect each
GPU's coordinate range. The planner limits each GPU to the mean pair count
rounded up plus at most 4,095 records. An additional `ordinal` experiment
uses the previous contiguous partition of the sorted block directory.
The planner rejects an empty rank, even on a small fixture. The driver
supports 1, 2, 4 or 8 GPUs and at most 50 million rows. Each GPU keeps its
own pairs plus the full coordinates and fixed-point deltas. A 12 GiB
allocation check includes the graph directory and a 512 MiB reserve for
small buffers and runtime overhead. The check does not constrain the CUDA
driver's own allocations.

## Reproduce on an isolated allocation

Run from this directory with Python, NumPy, SciPy, a C++17 compiler, OpenMP,
and a configured CUDA package build. Use a common rank-30 graph and a fixed
row-major float32 start. The [paired probe](../../compute-qualification/blocks/README.md)
documents how to create the graph from the audited KNN or CSR. The feature
prefix hash covers the first N rows, excluding the eight-byte fbin header.
Use the hash recorded when building that graph. Read the source and runtime
hashes from the same build before launching. No command here creates a
remote allocation.

```sh
set -eu
BLOCKS=../../compute-qualification/blocks
mkdir "$WORK"
g++ -O3 -std=c++17 -Wall -Wextra -Werror test-plan.cpp -o "$WORK/plan"
"$WORK/plan" "$GRAPH" "$N"
python3 -Bs "$BLOCKS/host/probe.py" "$PACKAGE"
python3 -Bs "$BLOCKS/host/probe.py" "$PACKAGE" --local-updates
bash build.sh "$PACKAGE/src" "$LIBRARY" "$WORK/local-step"
sha256sum "$PACKAGE"/src/{embedding_cuda_kernels.cpp,embedding_cuda_bridge.cpp,fast_knn_umap.cpp} \
    "$LIBRARY" "$WORK/local-step" "$BLOCKS/pair-kernel.cuh" local-* > "$WORK/sources.sha256"
python3 -Bs run.py "$WORK/local-step" "$GRAPH" "$START" "$FBIN" "$WORK/runs" \
    --n "$N" --allocated 4 --cards 1 2 4 --placement owner --seed 42 43 44 \
    --prefix-sha256 "$PREFIX_SHA" --timeout 240
python3 -Bs test-report.py "$WORK/runs/owner-1" "$N"
```

Set `--allocated` to the actual number of devices visible to nvidia-smi.
Use `--cards 1` for a single-card screen. Pass `--placement owner ordinal`
for a placement comparison and `--csr CONTROL.f32` to verify the seed-42
one-update control against a direct CSR fit made with identical inputs.
The timeout applies to each monitored process. Adjust for dataset size and
the number of cases before starting a run. The monitor rejects existing
compute processes. It never terminates another user's job.

## Audit and interpretation

The host checks simulate contributions across uneven row ranges, compare
exact arithmetic across partition counts, and test the production kernel
formulas on synthetic data. They do not measure CUDA throughput.

`run.py` checks the graph, start, binary and feature prefix before and after
the sweep. Each fit records rank timings, sampled host memory, sampled GPU
memory, utilization where the interval is long enough, and coordinate
components at the clamp. The monitor sees every reserved GPU, including
idle cards. GPU memory is device use during the interval and may include
driver overhead. A null peak indicates inadequate sampling.
The edge timer includes local updates. The owner-commit timer covers only
the update at an exchange. Logical bytes are the aggregate ring send volume
for a uint64 delta reduction and float32 coordinate gather. NCCL may choose
a different algorithm. These bytes do not measure physical traffic.

`complete.json` includes optimizer times, separate graph audit, placement,
upload and context timings, per-seed quality, median paired differences and median paired
speedups. Read `verified.json` only after all requested arms, seeds and card
counts have passed the consistency checks. Check output digests and compare
trustworthiness, continuity and neighbor preservation at 10, 30 and 100
within the same 2,000-row evaluation sample. These scores do not estimate
full-reference KNN recall. A successful audit does not establish that an
arm improves quality or speed. Use repeated matched trials before promoting
any candidate and report graph preparation separately.

## Add the 1M comparison to the existing four-card worker

The shell entry point accepts these arguments in order.

```text
worker.sh SRC_OR_DRIVER LIB GRAPH INIT FBIN RAW_PREFIX_SHA DEST ALLOCATED [all|1|2|4]
```

Pass the configured fastEmbedR `src` directory for a development build or
the exact prebuilt executable for a restored allocation. The shared library
must match the build receipt and resolve at the path used during linking.
The last two arguments distinguish reserved GPUs from active GPUs. For
example, `4 2` monitors all four cards and allocates UMAP work to cards 0
and 1. Use a new destination on every call. The default `all` runs the
one-, two- and four-card cases that fit the allocation. The default seeds
are 42, 43 and 44. `LOCAL_SEEDS=42` is for a single-seed screen only.

1. In the existing CPU builder's **flat** payload, retain `split.cu`,
   `pair-directory.hpp` and the matching `pair-kernel.cuh` from
   `compute-qualification/blocks`. Include `local-step.cu`, `local-plan.hpp`
   and this directory's `build.sh` as `build-local.sh`. Sign all inputs in
   the existing manifest. Run this after installing the package and building
   the other paired probe, with the builder's CUDAHOSTCXX and library path.

```sh
bash "$bundle/build-local.sh" "$work/src/fastEmbedR/src" \
    "$prefix/lib/R/library/fastEmbedR/libs/fastEmbedR.so" \
    "$prefix/bin/local-step" "$prefix"
/opt/conda/bin/python -IB "$bundle/verify-cubins.py" --fatbin "$prefix/bin/local-step" 120
# Append inside the existing library.sha256 generation step before its check.
(cd "$prefix" && sha256sum bin/local-step bin/local-step.source.sha256 >> library.sha256)
```

2. The flat execution payload adds `worker.sh`, `run.py` and `check.py`
   from here to the existing `monitor.py`, `quality.py` and `pair-score.py`.
   Preserve the outer source lock, runtime archive readback and library
   checksum checks. Always use the freshly generated files of this allocation.
   Run the following only after the original `pair-run.sh` passes. The
   input hash covers the raw float32 rows after the eight-byte feature header.

```sh
export QUALITY_PYTHON=/opt/conda/bin/python
export LOCAL_RUNTIME_PATH="$prefix/lib/R/lib:$prefix/lib:/opt/conda/lib"
raw=ae1fcd3870e3bd244f6cc4c3d0a0ec5bbedaac76e1ad2bd1d52c2ed73a0442e6
bash worker.sh "$prefix/bin/local-step" "$prefix/lib/R/library/fastEmbedR/libs/fastEmbedR.so" \
    pair-graph start.f32 prefix.fbin "$raw" records/local 4 all
test "$(cat records/local/status)" = 0
test -s records/local/verified.json
```

3. Add `--require local/verified.json --require local/status` to the
   outer publisher. Propagate any nonzero worker exit. Separate per-card
   invocations can use `records/local-1`, `records/local-2` and
   `records/local-4` with the matching final number. A split two- or
   four-card invocation requires `records/pair/inputs.sha256`,
   `records/pair/complete.json` and `records/pair/1/scores.json`.
   Set `PAIR_RECORDS` only when those receipts are located elsewhere.
   The checks bind the graph, initial layout, feature prefix and controls.
   If present, `pair-reference.f32` supplies an additional direct CSR check
   for seed 42. The shell copies only small resource logs, scores, checksums
   and audit files to the destination. It checks the copies before removing
   private scratch layouts. No KNN, graph construction or initialization runs
   in the worker. This timing is optimizer-only.
