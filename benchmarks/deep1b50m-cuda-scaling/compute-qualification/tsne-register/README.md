# Direct-ID t-SNE attraction on one GPU

This diagnostic isolates the attraction kernel for two-dimensional t-SNE
at 30 neighbors and perplexity 30. It uses four unequal partitions on one
physical GPU. Each partition reads the same global layout. For each directed
edge, the existing kernel adds the force at both endpoints with atomic
operations. The candidate accumulates the outgoing force of a row in
registers, then adds it to the source once. The other endpoint still receives
each contribution immediately. This changes the floating-point summation
order. Neither kernel stores an explicit affinity matrix.

The executable processes all rows. It measures only attraction. It does not
time KNN, repair, validation, input conversion, transfer, repulsion,
optimization, inter-GPU communication, or the complete fit. This test alone
cannot establish multi-GPU speedup or final embedding quality for Figure 6.

## Inputs

* Supply the same audited, repaired rank-30 graph to both arms. Use a
  headerless, row-major, little-endian uint32 file of neighbor IDs. Each row
  contains 30 non-self neighbors. Pass the index base explicitly as 0 or 1.
  The probe rejects an incorrect file length, an out-of-range ID, or a self
  edge. Neighbor quality, duplicates and repair provenance require a separate
  audit. The probe cannot infer a wrong base in every file.
* Use a fixed, finite, row-major float32 layout with no header. Store x then y
  for each row in little-endian order. Both arms use the same starting bytes.
  The supplied generator creates a reproducible test vector, using a normal
  distribution with standard deviation 0.1 and seed 420. This vector probes
  force arithmetic. Use the benchmark's matched initialization for full
  optimizer comparisons.

## Build and run

Use the checked-out candidate package source, R and a CUDA toolkit. Set
`NVCC`, `CUDAHOSTCXX` and `CUDA_ARCH` if necessary. The default target is
compute capability 12.0. From this directory, set `FASTEMBEDR` to the package
checkout, `IDS` to a one-based graph, and `OUT` to an existing writable
directory. Use new output paths for each run. The build extracts the
production attraction kernel and records source, executable and compiler
identities in the build directory.

```sh
n=50000000
bash build.sh "$FASTEMBEDR" "$OUT/build"
Rscript --vanilla make-start.R "$n" "$OUT/start.f32"
python3 -B ../monitor.py --cards 1 --timeout 300 --out "$OUT/monitor" -- \
  "$OUT/build/tsne-register" "$IDS" "$OUT/start.f32" "$n" 1
```

For zero-based files, change the last argument to 0. Repeat with 1,000,000
and 10,000,000 rows for screening, using the corresponding full graphs. Use
the same start file across builds at each size. Save the monitor receipt and
the input identifiers alongside the build hashes.

## Interpreting the output

The code alternates the order of the kernels. It runs two warm-ups per arm
and reports the median of ten CUDA-event timings per arm. Each timing covers
all four partitions. The final pair of force vectors must have relative L2
error below 0.00002 and positive finite reference norm. A force mismatch
returns nonzero status even if the candidate is faster. Require a matched
full-fit quality and elapsed-time comparison before adopting any change.

| Rows | ID input | Layout input | GPU arrays | Largest host arrays |
|---:|---:|---:|---:|---:|
| 1,000,000 | 120 MB | 8 MB | 136 MB | 16 MB |
| 10,000,000 | 1.20 GB | 80 MB | 1.36 GB | 160 MB |
| 50,000,000 | 6.00 GB | 400 MB | 6.80 GB | 800 MB |

These are calculated payloads in decimal units. GPU arrays hold 120 bytes
of IDs, 8 bytes of coordinates and 8 bytes of forces per row. Host staging
uses two reusable ID tiles of 65,536 rows, about 15 MiB together. These are
released before the force comparison allocates two copies of the output.
The CUDA context, runtime, allocator and any filesystem cache add overhead.
Report measured RAM and VRAM separately from these estimates.
