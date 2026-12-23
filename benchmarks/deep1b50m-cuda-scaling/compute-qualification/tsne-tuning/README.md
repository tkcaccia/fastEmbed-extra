# Matched resident t-SNE controls

Use the same audited graph, seed, initialization, card order, worker count,
FFT grid, optimizer schedule and package snapshot for each pair. Run in
separate R processes to avoid loading two builds in one process. Charge
initialization and setup to elapsed time and separate them from optimizer
time. Use the current single-card fit to check short-run displacement.
Measure full-run quality with identical samples using the parent protocol.
Use one global FFT on the first card and overlap it with attraction on all
cards. The [earlier interpolation experiment](../RESULTS.md) improved
four-card elapsed time by only about 2% at 1M. Its row-sharded FFT controls
belong to that original measurement. Current builds use the coordinator
for both the candidate and the controls below.

See the [single-GPU, source-row experiment](../tsne-register/README.md)
for a separate comparison of attraction kernels.

## Host validation

From this folder, set FASTEMBEDR to the isolated package source. The last
argument below is the directory produced by ../optimizer-control.R, with
1M rows and 30 neighbors in its little-endian input.ids and input.dist.
Omit that argument for just the synthetic cases.

```sh
c++ -O2 -std=c++17 -Wall -Wextra -Werror -I "$FASTEMBEDR/src" \
  scan.cpp -o "$TMPDIR/tsne-scan"
"$TMPDIR/tsne-scan" "$INPUT"
```

The scan checks zero- and one-based IDs, detection of self edges, mixed
bases, invalid IDs, negative and nonfinite distances, merged row ranges
and the float and double payloads. It does no GPU computation.

## Matched GPU controls

Create one clean copy per control and build it in its own R library.
Keep the reported source hashes in the run receipt. No package setting
selects these controls. Do not install the controls as production builds.

```sh
python3 control.py weighted "$FASTEMBEDR" "$WORK/weighted"
python3 control.py serial "$FASTEMBEDR" "$WORK/serial"
```

- **weighted** materializes the existing maximum-entropy probabilities.
  At 30 neighbors and perplexity 30 the corresponding implicit graph
  holds 4 bytes per edge, against 12 for float distances or 16 for double.
  These are graph allocation sizes, excluding the layout and workspace.
- **serial** queues graph uploads consecutively after layout packing.
  Compare its setup time with the overlapping uploads. Device stream
  scheduling is unchanged.

Use `paired.R` below for each build, with a unique output prefix. The
first argument points at the same 1M input directory as above. The runner
checks every fit's actual route and saves its exact coordinates. Use
`candidate` for the unmodified build. Compare the short tests before
proceeding to 750 iterations. Never combine the short and full times.

```sh
R_LIBS="$LIB" Rscript paired.R "$INPUT" "$OUT" candidate 4 3
```

For short-run displacement, regenerate the seeded start exactly as in
paired.R. Read each output as a two-column, row-major float32 matrix.
Compare the Frobenius norm of the difference between paired layouts to
the norm of the control's movement from that start. Reject a relative
difference above 0.002 or an invalid denominator. For 750 iterations pass
all layout paths in a single call to the parent quality module's
`measure` function and compare trustworthiness, continuity and preservation.
The top-level scale aggregator expects other methods too, so this isolated
experiment should not be merged into its Figure 6 results.

## Single-card force comparison

A CUDA arithmetic check compares the production attraction kernel with
an explicit probability array and with a constant probability. It uses
four unequal row ranges sequentially on one physical GPU. Its input is
a validated 1M rank-30 graph with zero-based IDs, float32 distances and
the 1M shared start from the UMAP optimizer diagnostic. The start is just
a numerical test vector. No UMAP output enters a t-SNE fit. The kernel
checks all 30 million conditional contributions and both ends of every
directed edge. It fails if the relative L2 force difference reaches
0.00002. The test does not exercise distributed interpolation or NCCL.

```sh
bash ../blocks/make-probe.sh "$SRC" "$LIB" "$TMP/force" ../tsne-tuning/force.cu
python3 ../monitor.py --cards 1 --timeout 90 --out "$TMP/force-watch" -- \
  "$TMP/force" "$INPUT" "$START"
```
