# Publication and replay map

The [January publication index](publication-index.csv) covers the article's
worked example E1, three tables and six other figures, plus eleven tables and
three figures in the supplement. Use the LaTeX label to identify a display
across editions. The [benchmark map](../../../benchmarks/publication-benchmarks.csv)
links those labels to local runbooks, code and evidence. The source file
and output fields in the publication index refer to the separate editable
JSS bundle. The prefix `companion/` means the root of this repository.

## Check the January edition

Run these commands at the checkout root. Supply the directory containing
the two compiled January auxiliary files to check labels, numbers, display
types and order. Omit the last command if you only have this repository.

```sh
python3 -B benchmarks/check-publication-benchmarks.py --links
python3 -B benchmarks/publication-20270102/verify.py
python3 -B benchmarks/publication-20270102/render.py output
python3 -B benchmarks/publication-20270102/render_workstations.py output
python3 -B benchmarks/publication-20270102/render_comparisons.py output
python3 -B benchmarks/check-publication-benchmarks.py --build-dir JSS_BUILD_DIR
```

The [January evidence guide](../../../benchmarks/publication-20270102/README.md)
describes the eight aggregate tables, the count grids and the scope of
each replay. The [worked example](../../../benchmarks/worked-example-flow18/README.md)
downloads the flow18 input and class dictionary before fitting. The USPS
comparison is now Table S5. Its [source record](supplement-evidence/s6-manifest.md)
keeps the original file name. To replay Figure S1 from the retained page,
run this command from `manuscript/jss`.

```sh
python3 -B replication/render-supplement-usps.py replication/supplement-evidence/usps-source-page.pdf supp-usps-umap.pdf --page 1
```

## GPU scaling on Deep1B 50M

Run these commands from `manuscript/jss` with R, Cairo graphics
and Liberation Sans installed.

    (cd replication/figure6-current && sha256sum --check --strict SHA256SUMS)
    Rscript --vanilla replication/figure6-current/verify.R replication/figure6-current
    Rscript --vanilla replication/figure6-current/render.R replication/figure6-current/figure6.csv figures/resident-gpu-scale.pdf

The [plot data and timing definitions](figure6-current/README.md) cover
the 1 January audit of 50 million Deep1B vectors. The three columns show
KNN, t-SNE and UMAP. Search is timed separately. The four cuML UMAP
fits all used one GPU and supplied initial coordinates. The integrated
RAPIDS comparison in Section 6.5 uses its own timer and appears only
in the text. The verification script recomputes the difference from
[the supplied-start records](figure6-current/rapids-umap.csv) and the
cuVS search time. The original comparison is documented in the
[eight-GPU workflow](../../../benchmarks/deep1b50m-cuda-scaling/rapids-integrated-8gpu/RESULTS.md).

To audit only the historical paired study that supplied the cuVS observations,
use the following command from `manuscript/jss`.

```sh
OLD_RUN="../../benchmarks/deep1b50m-cuda-scaling/resident-paired-20261211"
python3 -B replication/audit-figure6-receipts.py "$OLD_RUN/verified-receipts" "$OLD_RUN/report.py"
```

## Historical studies

The [resident CPU billion-row panels](../../../benchmarks/deep1b-1b-embeddings/repaired-ada-20261211/README.md)
come from a different hardware route than Figure 1. The five-size Mac
plots and prior comparator renderers under this directory refer to earlier
cohorts. The [supplement history](supplement-provenance.md) retains the old
numbering and sources. The historical CUDA comparison and its follow-up
remain separate in Table S3. The
[Table S4 contract](supplement-evidence/s4-comparator-contract.csv) distinguishes
requested settings from observed outcomes.

Full independent reruns need the original inputs, library versions and
hardware. A successful summary check alone provides no new fit measurement.
