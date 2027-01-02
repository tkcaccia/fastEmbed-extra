# Publication and replay map

The [January publication index](publication-index.csv) covers the article's
worked example E1, three tables and six other figures, plus eleven tables and
three figures in the supplement. Use the LaTeX label to identify a display
across editions. The `baseline_item` column records older names and
numbers. Use the `number` column for the January edition. The [benchmark map](../../../benchmarks/publication-benchmarks.csv)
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
downloads the flow18 input and class dictionary before fitting. For
Figure E1, run the following from the checkout root, choosing an output
directory that does not exist.

```sh
Rscript --vanilla benchmarks/worked-example-flow18/code.R NEW_OUTPUT_DIR
```

The USPS comparison is now Table S5. Its [source record](supplement-evidence/s6-manifest.md)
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

To audit the historical study that supplied the cuVS and cuML observations,
use the following command from `manuscript/jss`.

```sh
OLD_RUN="../../benchmarks/deep1b50m-cuda-scaling/resident-paired-20261211"
python3 -B replication/audit-figure6-receipts.py "$OLD_RUN/verified-receipts" "$OLD_RUN/report.py"
```

## Historical studies

Archived runbooks preserve the wording used when the investigators
released each study. The [January evidence guide](../../../benchmarks/publication-20270102/README.md)
takes precedence for display numbers and timing boundaries.

- Figure 1 and Table 2 use file-backed CUDA with repaired neighbors.
  The [resident CPU panels](../../../benchmarks/deep1b-1b-embeddings/repaired-ada-20261211/README.md)
  and original-graph fits belong to earlier editions.
- Table S2 and Figures 4, 5 and S2 use the completed four-core A4 study.
  Table S3 separates the cuML 26.6.0 archive and the cuML 26.12.0
  follow-up. The [Table S4 contract](supplement-evidence/s4-comparator-contract.csv)
  distinguishes requested settings from observed outcomes.
- The [supplement history](supplement-provenance.md) retains the earlier
  numbering. CPU scaling moved from Tables S7 and S8 to S6 and S7.
  Table S8 now covers the ten-billion-row component checks.

### Size and resident GPU figures

Figures 2 and 3 cover Linux and macOS at six sizes through 50M.
The five-size Mac plots are historical. The December 11 paired GPU
records contribute the four cuVS KNN timings and four supplied-start
cuML UMAP timings to [Figure 6](figure6-current/README.md). Its fastEmbedR
curves use the later resident and file-backed studies.

Full independent reruns need the original inputs, library versions and
hardware. A successful summary check alone provides no new fit measurement.
