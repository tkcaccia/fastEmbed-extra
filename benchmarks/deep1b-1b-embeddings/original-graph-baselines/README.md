# Original-graph Deep1B 1B baselines

The current manuscript reports the original-graph fits in **article Table 2**. [Publication benchmark map](../../../manuscript/jss/replication/benchmark-map.md)

These historical fits used the saved Deep1B graph before duplicate-aware
neighbor preparation was introduced. Each fit produced one billion finite
two-dimensional float32 coordinate pairs. The two cases use different
methods, graph representations, initializers, hardware, and package
revisions. They provide separate completion records and reference layouts
for visual comparisons with later duplicate-aware fits.

| Method and storage | Hardware | Completed schedule | Fit time | Peak fit-process RAM | Peak sampled GPU memory |
| --- | --- | ---: | ---: | ---: | ---: |
| [File-backed CUDA t-SNE](linux-cuda-file-backed-tsne/fit.json) | NVIDIA GeForce RTX 5060 Ti, one GPU | 250 + 500 iterations | 37,158.15 s | 21.73 GiB | 13.79 GiB |
| [Resident CPU UMAP](linux-cpu-resident-umap/fit.json) | Intel Xeon Gold 6442Y, 40 fit cores | 200 epochs | 73,623.55 s | 277.03 GiB | N/A |

Both clocks exclude KNN. The t-SNE clock starts with the saved lossless
packed graph and independent normalized PCA scores. PCA, normalization,
and graph packing have separate times in the fit receipt. The UMAP clock
starts with the saved weighted fuzzy graph and includes importing that
graph into RAM, spectral initialization, optimization, and the final
coordinate write. Its finite-coordinate audit took a further 60.29 s.

The t-SNE process recorded 77.68 TB of storage-accounted reads. The
64.75 GB maximum observed drop in available NVMe space covers the whole
volume. UMAP recorded 366.22 GB of storage-accounted reads and a separate
scheduler step peak RSS of 312.45 GiB. Its 8 GB final coordinate payload
is known. Peak temporary storage use was unmeasured in both jobs.

## Verified all-row plots

- [File-backed CUDA t-SNE full-extent density](linux-cuda-file-backed-tsne/density.png)
- [Resident CPU UMAP full-extent density](linux-cpu-resident-umap/density.png)

An independent density pass verified the full coordinate SHA-256 during
each of its two bounded scans. The committed grid for each case contains
one billion counts with no sampling. Each cell of a 1,024 by 1,024 grid
is an unsigned 64-bit count. The plot uses log10 of one plus the count.
Each plot has its own color limit.

## Rebuild the plots

From this directory, use Python 3 with NumPy and Matplotlib, plus gzip and
a SHA-256 checksum tool. On Linux, the following commands check the
artifact manifest, unpack the two grids into a new working directory,
and call the shared renderer. The renderer independently verifies the
uncompressed hash, total count, and maximum bin count.

```sh
sha256sum -c SHA256SUMS
render_dir=$(mktemp -d)
for example in linux-cuda-file-backed-tsne linux-cpu-resident-umap; do
    mkdir "$render_dir/$example"
    cp "$example/density.json" "$render_dir/$example/"
    gzip -dc "$example/density.u64.gz" > "$render_dir/$example/density.u64"
    python3 ../quality-panel/renderer/layout.py render --bundle "$render_dir/$example"
done
printf '%s\n' "$render_dir"
```

The working directory receives fresh PNG and PDF plots. The archived
PNG is a view of the same grid. Encoding and rendering versions can
affect image-file bytes. The grid is the numerical plotting input.

## Identify the historical fits

The two `fit.json` records preserve the package and runtime hashes, input
identity, settings, fit stages, and resource scopes. The
`coordinate-audit.json` files retain their original bytes. Each density
receipt binds the coordinate audit and the full layout digest. The
original resident worker's fit receipt serialized the large filesystem
stamp integers at lower precision. Its verifier checked the other
input fields and the deterministic rounding against the separate
exact input record. Both independent density scans verified the full
coordinate digest.

The CUDA run used a losslessly packed rank-30 graph and its verified
unpacked uint32 ID file, with perplexity 30, seed 42, and fresh
initialization from the separately hashed PCA scores. It used eight
allowed CPU workers, three effective CPU workers in the fit receipt, an
observed 24,807,411,712-byte RAM cap, and a 14 GiB device cap.
The pinned `tsne()` call used `backend = "cuda"`,
`storage = "file_backed"`, `devices = 0L`, `checkpoint = TRUE`,
`resume = FALSE`, and the two schedule phases in the receipt.
Its packed-graph descriptor required the recorded input and carrier
identities.

The CPU run used a 366,218,437,143-byte lossless weighted frame
containing 52,075,892,202 directed edges. It entered the pinned native
UMAP worker with `cpu_update = "synchronized"`, `resident_graph = TRUE`,
`layout_storage = "memory"`, `n_threads = 40L`, and
`checkpoint_every = 0L`. The separately timed spectral initialization
used 50 iterations and an eight-column basis, with two columns per
matrix product. The initializer remained in memory, so there is no
separate initializer file checksum. [Pinned native CPU implementation](https://github.com/tkcaccia/fastEmbedR/blob/b8b84cc65f86dcdf13a4fd6868a4f1ac475ddead/src/massive_matrix.cpp#L7172-L7203)

The companion repository supplies the plot inputs and verification
metadata. Repeating either historical fit also requires the matching
native build, original saved graph or carrier, and, for t-SNE, the
matching PCA score file. The large fit inputs, coordinate files, and
site-bound launcher are kept with the original records. Use the separate
[Deep1B input acquisition and full-layout procedure](../quality-panel/README.md)
for the dataset release and the commands that produce a verified
density grid from a retained coordinate file.
