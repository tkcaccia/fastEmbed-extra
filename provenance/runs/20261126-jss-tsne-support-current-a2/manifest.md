# Complete the matched t-SNE support-width comparison

All 18 CPU fits in Ada array 1688380 completed successfully.
COIL-20 (1,440 rows), MNIST (70,000 rows), and MetRef (873 rows)
each used three paired seeds and four bound physical Intel Xeon
Gold 6442Y cores. Each paired fit uses the same exact 90-candidate
FAISS Flat graph and the same PCA start at perplexity 30. Both
widths call the public `tsne_knn()` interface and time the supplied
neighbor selection, affinity construction, FFT optimization, and
layout return. Computation of the common graph and starts,
process and input loading, and quality scoring are outside the
fit clock. Process RSS includes the already loaded objects.

At width 30, trustworthiness and Preserve@30 were higher in
all nine seed pairs. COIL-20 majority-vote label accuracy was
higher at width 90 in all three seeds. On MNIST the median
fit times were 17.245 and 21.513 seconds, and the median
high-water RSS was 401.7 and 480.0 MiB at widths 30 and 90.
MetRef's median times differed by 0.010 seconds. The scores
compare neighbors within all COIL-20 and MetRef rows and 2,000
fixed MNIST rows. Every fit returned a finite two-dimensional
layout for all input rows.

The [initial publication](../20261126-jss-tsne-support-current-a1/manifest.md)
preserves the submission, image lock, verified controls, and
local iris checks. The [terminal accounting](evidence/accounting.tsv)
and each case's source, configuration, memory and quality
receipts follow from the same submitted array. The archived
October comparison remains reproducible from its
[original receipt](../20261125-jss-tsne-support-archive-a1/manifest.md)
and the [historical TeX table](archived-october-table.tex).

## Replay

From the companion root, verify the compact receipts and regenerate
the aggregate and Table S6.

```sh
run=communication/runs/20261126-jss-tsne-support-current-a2
(cd "$run" && sha256sum -c --strict SHA256SUMS)
python3 -B "$run/summarize.py" "$run/evidence" | cmp - "$run/evidence/summary.csv"
python3 -B manuscript/jss/analysis/render_tsne_support_current.py \
  "$run/evidence/summary.csv" | cmp - manuscript/jss/generated/diagnostic_support_width_table.tex
```

## Publication checks

The article and supplement contain 28 and 59 pages. Article pages
17–18 and supplement pages 14–17 were inspected after compilation.
The [PDF and auxiliary hashes](pdf-and-aux.sha256) identify the
build used for the replication index.
