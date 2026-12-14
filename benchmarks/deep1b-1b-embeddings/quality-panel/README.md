# Deep1B full-layout quality and plotting

This recipe uses the original one-billion-row Deep1B order to compare finished
2D t-SNE and UMAP layouts. It reports exact Euclidean trustworthiness and
neighbor preservation at 30 within the same 2,048 original rows. The separate
density renderer counts all one billion rows, including extreme and duplicate
coordinates. Full-reference KNN recall and full-reference embedding overlap
are separate analyses.

## Acquire and regenerate the feature sample

Acquire the original Yandex DEEP-1B float32 base and preserve its published row
order. Cite the competition report when using the data. [Dataset release](https://big-ann-benchmarks.com/neurips21.html#benchmark-datasets) · [Original base file](https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Competition report](https://arxiv.org/abs/2205.03763)

The 384,000,000,008-byte file begins with two little-endian
uint32 values, 1,000,000,000 and 96, then holds row-major little-endian float32
features. The base, its training subsets, and its held-out query data have
different roles.

```sh
python3 panel.py prepare --source /path/to/base.1B.fbin --output reference
```

The program verifies the extent and header, reads the fixed rows by direct file
offsets, and checks the 786,432-byte feature sample against SHA-256
`851e2b4f65df1d3a76e6a57b6db4e2c425171d1f4a474342064912fc891411f6`. The
verification covers those rows. It does not hash the full feature file.
`reference/panel.json` is reproducible across machines and contains no source
path, filesystem identity, or timestamps. Keep `features.f32` local.

The draw uses the literal seed `fastEmbedR/Deep1B/final-quality-panel/v1/418/`
followed by the eight-byte unsigned big-endian counter starting at zero. The
first eight digest bytes are interpreted as an unsigned big-endian value.
After rejecting the last incomplete modulo interval, take the remainder
modulo 1,000,000,000 and add one. Keep 2,048 distinct IDs and sort. The
independent original capture is documented in `captured-reference.json`. Its
archived hashes refer to the original sealed receipt and are distinct from a
locally regenerated panel. The private seal metadata and actual feature bytes
stay in the original evidence store.

## Verify and plot each completed layout

Use the fit's own terminal verifier before scoring or plotting. Confirm its
full schedule, package source commits, native backend, storage, graph and
initializer provenance, and clean exit. Save the verified source-specific summary
as `terminal-evidence.json`. Bind it in a normalized `terminal.json` using
these fields. The source-specific verifier remains responsible for interpreting
its worker and cleanup evidence.

| Fields | Values |
| --- | --- |
| `site`, `backend`, `storage` | `chiamaka` / `cuda` / `file-backed`, `mac` / `metal` / `file-backed`, or `ada` / `cpu` / `resident` |
| `method` | `tsne` or `umap` |
| `status`, `exit_code`, `cleanup` | `verified_full_fit`, integer `0`, `clear` |
| `completed_iterations`, `completed_epochs` | Integer `750` and JSON `null` for t-SNE, or JSON `null` and integer `200` for UMAP |
| `rows`, `dimensions` | Integers `1000000000` and `2` |
| `package_commits` | Object with the full Git SHAs of `fastEmbedR`, `faissR`, and `gpuinfo` |
| `graph_sha256`, `layout_sha256` | Verified SHA-256 of the primary graph input and completed layout |
| `initializer_sha256` | Verified SHA-256 of the initializer file, or JSON `null` for the Ada resident UMAP initializer generated inside the fit |
| `initializer_provenance` | For the generated case, `kind=resident_cpu_spectral`, seed, iterations, basis columns, source graph digest and exact repair digest |
| Optional input and build digests | Record `graph_carrier_sha256`, `graph_repair_sha256`, `runtime_patch_sha256`, and `runtime_build_sha256` when applicable |
| `terminal_evidence_sha256` | SHA-256 of the source-specific terminal evidence file |

The generated initializer recipe records how the verified fit initialized its
resident coordinates. It supplies no bytewise initializer comparison with
another backend. Sparse graph repairs and build patches retain their own
identity separate from the base graph and Git commit.

An all-row `coordinate-audit.json` must contain the integer fields
`finite_rows`, `dimensions`, and `bytes`, plus the layout `sha256`. The
renderer independently checks that digest during both bounded passes. It
retains the file identity used across both passes in `density.json`.

```sh
python3 renderer/layout.py aggregate --input layout.f32 \
  --audit coordinate-audit.json --rows 1000000000 --method tsne \
  --backend cuda --storage file-backed --hardware 'GPU model and count' \
  --output density-bundle
python3 renderer/layout.py render --bundle density-bundle
```

For Ada CPU, use the included `renderer/render-ada.sbatch` on a compute
allocation, with `FER_DENSITY_TOOLS` pointing at the renderer directory. It
sets the CPU backend. Use the actual processor and core count. Transfer the
small verified grid for rendering elsewhere. To compare equal log-count color
scales, use the same `--max-count` across panels, at least as large as every
panel's maximum bin count.

## Extract the panel coordinates and score

Extract on the host storing the full coordinate file, before moving or
replacing it. On Ada, use an active Ada Slurm compute allocation. The extractor
checks the local host against the allocation's host list.

```sh
python3 panel.py extract --site chiamaka --method tsne \
  --panel reference/panel.json --terminal terminal.json \
  --terminal-evidence terminal-evidence.json --audit coordinate-audit.json \
  --coordinate-proof density-bundle/density.json --layout layout.f32 \
  --output chiamaka-tsne
```

Each extract reads only the 2,048 selected rows. Keep the emitted 16 KiB
float32 sample and its JSON receipt together for scoring. The sample binds
the full coordinate checksum, verified density identity, terminal evidence,
and row selection.

```sh
OPENBLAS_NUM_THREADS=1 python3 panel.py score --panel reference/panel.json \
  --features reference/features.f32 --output quality-panel.json \
  chiamaka-tsne chiamaka-umap mac-tsne mac-umap ada-tsne ada-umap
```

Score available cases by supplying the corresponding extracted directories.
The report identifies unavailable cases in `missing_slots`. Report each
score as an exact **within-sample** rank metric. Check graph and initializer
identities before interpreting performance or quality differences by backend.

## Follow the historical t-SNE outlier rows

The fixed selection supplies 7,271 rows from the marked arc, 8,518 distant
rows in 45 recorded groups, and 2,048 controls. The marked arc is a subset
of the distant rows. The archives contain only row and group IDs in the
original Deep1B order. The selection follows the earlier layout, so the
diagnostic describes those rows and cannot estimate a population rate.

```sh
python3 -B -S track-historical-tsne-tail.py \
  --selection historical-selection/selected-rows.npz \
  --groups historical-selection/tail-groups.u32 \
  --terminal terminal.json --terminal-evidence terminal-evidence.json \
  --audit coordinate-audit.json --density density-bundle/density.json \
  --layout layout.f32 --output historical-tsne-tail.json
```

The audit uses standard Python and reads 10,566 distinct rows from the
verified t-SNE layout. It measures each radius from the control centroid
in units of the control 95th percentile radius, then reports summary
radii and counts beyond 1.5 units. These measures are invariant to
translation, uniform scale, and rotation or reflection. Run this step
inside a Slurm compute allocation on Ada. The output records the
terminal, layout, and selection digests.

## Local verification

Sample extraction uses Python 3.8 or later with its standard library.
Scoring uses NumPy, aggregation needs a C++17 compiler, and rendering needs
Matplotlib. Tests build and score small synthetic inputs.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m unittest -v test_panel
python3 -B -S -m unittest -v test_historical_tail
(cd renderer && OPENBLAS_NUM_THREADS=1 python3 -B -m unittest -v test_layout)
```

The replication directory contains source, tests, and a redacted capture
receipt. Keep downloaded features, generated coordinates, and the runtime
receipts that contain filesystem details on the storage host.
