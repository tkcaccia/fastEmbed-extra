# File-backed CUDA UMAP validation

For the 50M comparison on 1, 2, 4 and 8 GPUs, follow the
[Figure 6 embedding protocol](../file-backed-embeddings/README.md).

This independent check exercises the coordinated optimizer on one and two
GPUs. It writes to a fresh output directory and leaves the measurements in
[Figure 6](../../../manuscript/jss/replication/figure6-current/README.md)
untouched.

Use Linux with an exclusive allocation, two visible NVIDIA GPUs, NCCL,
`nvidia-smi`, R with CUDA and NCCL builds of fastEmbedR and faissR, jsonlite,
Python 3, NumPy and SciPy. The R package runs the fit. Python runs the
[resource monitor](../compute-qualification/monitor.py) and
[output checks](../resident-current/inputs.py). Record the package commits
when building. Each fit saves the installed versions, remote revisions when
available and checksums of the installed code.

## Run from saved nearest neighbors

From this directory, supply a common prefix for two headerless little-endian,
row-major files. For example, `data/knn.indices.u32` holds 30 distinct one-based
neighbor IDs per row, excluding the row itself. `data/knn.distances.f32` holds
their Euclidean distances in the same order. Each file contains 120 bytes per
row. The runner accepts 10 million or 50 million rows and never computes KNN.

```sh
python3 -B run.py data/knn results-pair
```

On a single-GPU host add `--cards 1` for a regression check. To score the
50M layout, add `--features data/input.f32` to the command. Use the ordered
50M × 96 float32 matrix from the [resident input protocol](../resident-current/inputs.py).
The check verifies the full matrix digest, the sampled KNN distances and
input recall on 128 queries. It evaluates trustworthiness, continuity and
neighbor preservation on a separate 2,000-row panel at 10, 30 and 100
neighbors. It also searches all 50 million layout rows for each of the 128
queries and counts recovered input neighbors at 30. Identical layouts need
only one scoring pass. Without features the checks establish consistency
between devices and cannot establish embedding quality against the input.

## Read the results

Both fits call `umap()` with explicit devices, eight CPU workers and seed 42.
Each call builds the reciprocal fuzzy graph anew, runs 50 spectral iterations
on the first GPU, then optimizes for 200 epochs and writes the coordinates.
The timer includes all of these stages. Opening and validating the saved KNN
is timed separately. The monitor allows up to two hours per fit.

| Rows | Host workspace | GPU workspace per device |
|---:|---:|---:|
| 10M | 3.5 GiB | 1.125 GiB |
| 50M | 12.8 GiB | 4.625 GiB |

These budgets limit package workspaces. Device contexts and runtime overhead
require additional space. A second GPU also adds graph cache capacity. A
speedup can therefore reflect both less data transfer and parallel computation.

- `gpu1/fit.json` and `gpu2/fit.json` contain wall times in seconds, native
  counters, process I/O in bytes and the graph bytes sent to each GPU. Native
  stages can overlap. GPU transfers differ from physical storage reads.
- `monitor1/resource-audit.json` and `monitor2/resource-audit.json` summarize
  sampled process RAM and GPU usage in MiB and peak allocated output and
  scratch space in bytes during each fit. Both fits retain their graph files.
- `verified.json` appears only after the required checks pass. In paired mode
  the two graph digests, starting coordinates, update counts and final layouts
  must agree exactly. Every coordinate must be finite and each axis must
  vary. Both GPUs must own edges and receive graph transfers in the dual fit.
  A failed check preserves the fit directories for inspection.

See the [50M single-card control](chiamaka-50m.md) for the effect of
scheduling with hardware, graph and initial coordinates held fixed.

## Verification on 26 December 2026

Use [fastEmbedR 870c479](https://github.com/tkcaccia/fastEmbedR/commit/870c4795d691b8f9e9fc242982d88376022f07d1)
and [faissR c438a0c](https://github.com/tkcaccia/faissR/commit/c438a0c2c2d3cf50b71cd101269b781895b90518).
The validation build used the same R and native source as the release.
The final package test includes a correction to its small fixture's
host memory allowance. The public runner reproduced the 10M graph,
spectral coordinates and final layout on a GeForce RTX 5060 Ti.
The instrumented comparison below ran on two RTX PRO 6000 Blackwell
Server Edition cards with one fit at each device count. The runner above
uses the same public calls and records the package's own stage counters.
The table uses wall clocks around the corresponding stages.

| Measure on 50M rows | One GPU | Two GPUs |
|---|---:|---:|
| Import and validate neighbors, s | 32.139 | 32.001 |
| Construct fuzzy graph, s | 78.626 | 77.855 |
| Spectral initialization, s | 74.400 | 75.444 |
| Optimize and write layout, s | 162.670 | 98.428 |
| Full public call, s | 315.700 | 252.107 |
| Total with import, s | 347.839 | 284.108 |
| Peak sampled RAM, GiB | 10.64 | 10.64 |
| Peak memory per selected GPU, MiB | 5,303 | 5,783 each |
| Peak additional scratch, GiB | 15.94 | 15.94 |
| Optimizer graph uploads, GB | 100.90 | 34.79 |

The second GPU reduced total time by 18.3%. The graph cache on the cards
grew from 35.3% to 70.6%. The operating system reported zero physical
reads during both public calls, so these times cannot predict scaling
when graph blocks must be reread from disk. At 10M the corresponding
total times were 59.756 and 53.282 seconds. Both comparisons measure the
effect of adding a device with the same software.

The two 50M layouts were identical. On the 2,000-row panel, trustworthiness,
continuity and neighbor preservation at 30 were 0.8078, 0.8359 and 23.16%.
When each of the 128 reference queries instead searched all 50 million
coordinates, six of the 3,840 exact input neighbors occurred among the
30 closest points. The saved graph itself contained 3,827 of those 3,840
neighbors. These measures assess different stages. Matching coordinates
establish numerical agreement across the two configurations. They do
not establish the accuracy of the embedding relative to another method.

For an exact replay, compare SHA-256 digests of the ordered files.
Different saved graphs can produce different layouts.

| File | SHA-256 |
|---|---|
| 50M neighbor IDs | `8cd105020acfad361465064d3eb5b3be329870de2ffbbda729056c5f8c140fd7` |
| 50M distances | `621ca5cd0fa8487c674808b546fe944448db128b264dd970c1634d83a5ebd21a` |
| 50M output | `8aead041459aa717895b0555b58c9ff757c0a4b376b5ed021bc8bad59ace221a` |
