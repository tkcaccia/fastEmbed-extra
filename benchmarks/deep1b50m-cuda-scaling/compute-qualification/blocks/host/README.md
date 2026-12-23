# CPU arithmetic diagnostic for coordinated UMAP

This runs the scalar CUDA edge update, draws, learning-rate schedule,
fixed-point scale selection and final coordinate clamp on the host.
It extracts the functions from a source checkout, prints source hashes
and compiles a temporary OpenMP executable. No GPU or CUDA SDK is used.
Integer atomic additions use relaxed ordering and ties round to even.
A barrier separates each accumulation from its layout update.

Run from this directory with a C++17 compiler supporting OpenMP on Linux.
Use an empty output directory for the large fixture.

```sh
python3 -Bs probe.py "$FASTEMBEDR"
mkdir "$RESULTS"
sha256sum "$START" "$CSR"/{ptr,ids,weights} probe.py host.cpp > "$RESULTS/inputs.sha256"
python3 -Bs probe.py "$FASTEMBEDR" "$CSR" "$START" "$RESULTS" 1000000 200 1
OPENBLAS_NUM_THREADS=1 python3 -Bs score.py "$FBIN" "$CSR" "$RESULTS" "$CUDA"
```

The smoke test combines uneven rows, row lengths across warp boundaries,
and pruned edges. It checks all 1/2/4/8 partitions over the first 24
epochs of a 200-epoch schedule with one and four workers. Full inputs
use the graph from ../save-csr.R and the row-major control start.
Pass positive counts for interleaved blocks of eight rows or negative counts
for consecutive fractions of each row. For example 1 2 4 8 tests four row
schedules. The seed is fixed at 42 and each fit uses four CPU workers.
Each scheduled edge has exactly one owning phase. More than one phase
means subsequent edges see updated positions. The clamp also runs after
each phase. Counts at the boundary include repeated visits.

Scoring requires the original stride10.fbin, its features.json manifest,
and the matched CUDA optimizer reference directory. It reproduces the
original 2,000-row sample and both CUDA scores before saving new results.
The diagnostic can assess arithmetic and schedule sensitivity, but host
arithmetic and CUDA may round differently. CPU timings cannot predict
CUDA communication or synchronization costs.
