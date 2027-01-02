# January publication evidence

These aggregate measurements support the 2 January edition. The
[benchmark map](../publication-benchmarks.csv) identifies each display.
Run the checks from the repository root with Python 3.10 or later.
Rendering needs NumPy and Matplotlib. No GPU or input dataset is required.

```sh
python3 -B benchmarks/publication-20270102/verify.py
python3 -B benchmarks/publication-20270102/render.py output --figure 1
python3 -B benchmarks/publication-20270102/render.py output --figure S3
python3 -B benchmarks/publication-20270102/render_workstations.py output
python3 -B benchmarks/publication-20270102/render_comparisons.py output
(cd output && sha256sum --check ../benchmarks/publication-20270102/RENDER_SHA256SUMS)
```

The first command checks the [file hashes](SHA256SUMS), grid counts,
timing sums, eligibility and coverage. It also checks [all 586 printed
cells](check_cpu_tables.py) across Tables S2, S6 and S7, including
rounding, footnotes, row order and the distinction between peak memory
through fitting and peak memory through worker exit. Each rendering script
uses the summaries for the indicated figures. Use the versions
below for each command to match the reference hashes. The final command
checks all seven published outputs. Font and graphics libraries
can also affect file hashes.

| Display | NumPy | Matplotlib | Output |
| --- | --- | --- | --- |
| Figure 1 | 2.2.6 | 3.10.8 | `deep1b-billion.pdf` |
| Figures 2 and 3 | 1.21.5 | 3.5.1 | `deep1b-tsne-scale.pdf`, `deep1b-umap-scale.pdf` |
| Figures 4, 5 and S2 | 1.21.5 | 3.5.1 | `comparative-cpu-tsne.pdf`, `comparative-cpu-umap.pdf`, `comparative-cpu-pca.pdf` |
| Figure S3 | 1.21.5 | 3.5.1 | `imagenet-tsne-affinities.png` |

The [density files](densities) hold only counts and display metadata.
Figure 1 uses the full 1,024 × 1,024 CUDA histograms, stored by vertical
then horizontal bin as little-endian unsigned 64-bit integers. Figure S3
uses 600 × 600 histograms of the two ImageNet layouts with perplexity
30, stored by horizontal then vertical bin as unsigned 32-bit integers.
The code transposes these counts for display. Both panels of a pair
share a color scale. Every input row contributes once to its own panel.
The grids contain no images, labels, features, neighbor lists or row-level
coordinates.

## Reading the summaries

- [Table 2 and Figure 1](summaries/billion.csv) cover two independent
  file-backed CUDA fits from saved rank-30 neighbors. Neither timer
  includes KNN. The 750-iteration t-SNE fit used supplied PCA scores.
  Its blank graph and initialization fields indicate no separate charge.
  The 200-epoch UMAP total includes fuzzy graph construction and checks,
  fresh spectral initialization and optimization with checkpoints.
  The two fits used different package revisions. The common 2,048-row
  panel identifies the sample used for quality scoring only.
- [Figure 2 controls](summaries/figure2-controls.csv) list the 117 completed
  fits by seed, backend and storage mode, with a fingerprint for each fit
  record. All used 30 neighbors, perplexity 30 and 250 + 500 iterations.
  The [timing check](replay_figure2_controls.py) recomputes the minimum,
  median and maximum in each of the 43 measured configurations and checks
  all five memory refusals. Resident fits report the PCA solver. For
  file-backed fits we inferred PCA from the worker and package source
  because the records identify only the initialization backend.
  These records do not establish identical starting coordinates.
- [Figures 2 and 3 and Table S11](summaries/workstations.csv) cover six
  Deep1B sizes from 1M to 50M. Each system used eight CPU workers or one
  GPU. Fit times exclude KNN. Time and memory fields give the median
  and range for repeated fits and the observed value for single fits.
  The 50M extension used a shared HNSW graph and one fit per eligible
  configuration. The 20M Linux resident CPU UMAP fit also ran once.
  Only file-backed fits had caps of 16 GiB host RAM and 12 GiB VRAM on
  Linux or 28 GiB unified memory on the Mac. Linux RAM is process RSS
  and Mac memory is the process's unified-memory footprint. The December
  17 t-SNE and December 22 UMAP summaries yield 43 and 46 timings out of
  48, respectively. Blank timings mark resident memory limits.
  UMAP used fastEmbedR `961999d6563b11408aa3bf8629d7aa4ee9f84ef1` on
  Linux and `eb9e22c154e5b6934d7fde37cd49ad968c89396c` on the Mac, with
  faissR `72223c7995fa1a0ef0b74ef2ec8b2d2b14c8b1ec` on both.
- [Figures 4, 5, S2 and Table S2](summaries/cpu-comparison.csv) use
  four CPU cores. Of 154 cells, 138 report medians across three seeds
  and six report one long fit. Ten cells reached the two-hour limit.
  The timing scope identifies the public call or direct library fit.
  These are the final results of the [Ada A4 comparison](../linux/ada-table-s2-same-fit-recall-20261214/a4/README.md).
  That runbook records the submission stage. The completed study had
  420 successful fits, 30 timeouts and 12 repeats skipped under the
  single-fit rule.
- [Table S3](summaries/cuda-comparison.csv) preserves two independent
  44-cell resident CUDA cohorts. Panel A used cuML 26.6.0 and has 43
  medians and one invalid fitted KL divergence. Panel B used cuML
  26.12.0 on a GeForce RTX 5060 Ti with two CPU cores, fastEmbedR
  `dca5f58acdc5a764294486f4152c59d3024073c0` and faissR
  `aac6cbeabaae71bd76305e07188645826a3b184d`. Its 40 medians use
  five fits after a warm-up. ImageNet cuML UMAP ran once. Three
  configurations reached memory limits. Both panels include neighbor
  search and end with synchronized host coordinates. The L40S runbook
  describes a separate proposal. The editable supplement assembles
  panels A and B in `supplement-body.tex` from `replication/supplement-s3.tex`
  and `replication/dec17-cuda-comparison/s3-a3-panel.tex`.
- [Table S5 and Figure S1](../../manuscript/jss/replication/supplement-evidence/s6-manifest.md)
  compare two UMAP workflows on USPS. The verifier reads the original
  job records and prints the measured medians and paired time ratio.
  The figure uses both archived layouts from seed 42.
- [Tables S6 and S7](summaries/cpu-scaling.csv) cover 644 resident CPU
  fits in 216 configurations. Both methods used supplied neighbors.
  The single-worker Deep1B 10M entries are single fits. The other 214
  cells report three-fit medians. The tables use
  `reported_rss_through_call_kib` divided by 1,048,576 to give peak
  resident memory in GiB at fit return. The separate
  `reported_worker_peak_rss_kib` includes subsequent scoring and can
  be higher. The `workers` field counts bound cores. On MetRef, UMAP
  used 20 optimizer workers when bound to 24, 32 or 40 cores, as
  recorded in `native_host_workers`.
- [Table S8](summaries/index-components.csv) records synthetic operations
  at ten billion logical rows. [Run the component checks](indexing/README.md)
  on a Linux CPU with synthetic data. They exercise the specified operations
  without performing a complete search, PCA or embedding at that scale.
- [Table S9 and Figure S3](summaries/imagenet.csv) compare three t-SNE
  settings on 1,281,167 ImageNet rows. The timed fit excludes KNN,
  PCA and output. The class check searched the full layout for each
  of 2,000 query rows. Figure S3 shows the two fits at perplexity 30.
- [Table S10](summaries/matched-width.csv) compares 30 and 90 neighbors
  at perplexity 30 on each of eleven datasets. Each setting used
  three fits. Quality was evaluated at 30 neighbors.

## Provenance and scope

[Origins](origins.csv) records the SHA-256 of each input record before
aggregation or removal of operational fields. It distinguishes like-named
files by study. The public file hashes apply to the resulting summaries
and grid files. Storage compression can change a file digest without
changing the counts. Each grid JSON also gives the digest of its uncompressed
array. The summaries preserve missing measurements. They allow independent
checks of the reported comparisons but cannot reconstruct individual
traces, score new queries or establish performance on another package build.

The [dataset guide](../../DATASETS.md) describes access to the original
inputs. Follow the providers' terms for any independent rerun.
