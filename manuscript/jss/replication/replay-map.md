# Publication and replay map

[The publication index](publication-index.csv) covers the three article tables,
six article figures, nine supplementary tables and two supplementary figures.
The LaTeX label is the stable identifier. The display number comes from the current LaTeX build. The old item identifies the corresponding source in the supplied
22-page article or 36-page supplement. A change to a caption or page does not
change a benchmark's identity. Fit identities and outcome eligibility are documented in the
[benchmark guide](../../../benchmarks/README.md).

Paths beginning with `replication/`, `figures/` or a TeX filename are relative
to the publication source directory. `companion/` denotes the
[fastEmbed-extra checkout](https://github.com/tkcaccia/fastEmbed-extra).
Compact historical run records are under `provenance/runs/`. The editorial
baseline was `fcec2a10c2a5185f2485a454dc9ea46d20b36d21`. Check the
underlying fit locks for package and runtime versions.

## Replay the existing evidence

Run commands from the publication source directory. Set `COMPANION` to
the checkout root and `REPLAY_OUT` to an empty writable directory. The
commands below render from retained measurements.

### Size and resident GPU figures

```sh
python3 -B replication/render-main-results.py
```

This redraws Figures 2 and 3 for the 20 complete Mac configurations
per method, and Figure 6 for the 26 verified fits from completed
allocations. The archived CSVs preserve the original eligibility records.
The renderer verifies that both embedding methods share one Mac graph
at each size. To recalculate seed ranges from the companion receipts, run
`python3 -B replication/render-main-results.py --archived-runs "$COMPANION/provenance/runs"`.

Verify the Figure 6 terminal receipts using the companion campaign's report
program and sealed receipt collection:

```sh
GPU_RUN="$COMPANION/benchmarks/deep1b50m-cuda-scaling/resident-paired-20261211"
python3 -B replication/audit-figure6-receipts.py "$GPU_RUN/verified-receipts" "$GPU_RUN/report.py"
```

### BILLION-PLOTS

```sh
python3 -B "$COMPANION/benchmarks/deep1b-1b-embeddings/repaired-ada-20261211/render-panels.py" "$REPLAY_OUT/billion"
```

The companion renderer rebuilds the Figure 1 panels from the sealed t-SNE and
UMAP count grids and writes `figure-1-deep1b-layouts.pdf`. The included
`figures/deep1b-billion.pdf` is the archived render used for this layout. This
replay does not use the full coordinate files. Table 2 separates the measured
KNN producer, original-graph fits and repaired-graph fits. Do not substitute
the separate KNN continuation total or add a nested stage a second time.

### CPU-PLOTS

```sh
python3 -B replication/prepare-ada-table-s2.py --archived-order --output "$REPLAY_OUT/cpu"
```

Figures 4 and 5, Supplementary Figure S2, and Supplementary Tables S2 and S3 use the prepared input manifest to order datasets by row count, breaking ties alphabetically. This command replays the retained measurements.

### Supplementary quantitative tables and USPS figure

```sh
python3 -B replication/build-supplement-tables.py
python3 -B replication/render-supplement-usps.py \
  replication/supplement-evidence/usps-source-page.pdf \
  "$REPLAY_OUT/supp-usps-umap.pdf" --page 1
```

The table renderer uses the compact S2 and S3 ledgers and the bundled Ada
source page. The figure renderer crops the two original seed-42 USPS
panels and draws their digit key. The [source page records](supplement-evidence/source-page-lineage.md)
give the archive identity. Neither replay requires the full earlier supplement.

To independently derive the S3 cases, extract the sealed
`provenance/runs/20261125-jss-paired-cuda-quality-a1/receipts.tar.gz`
into an owned replay directory. Use
`python3 -B replication/supplement-evidence/render_archived_cuda_timings.py RECEIPTS_DIR CASE_TABLE LATEX_TABLE --check-pdf outputs/fastEmbedR_JSS_supplement.pdf`.
Provide the extracted receipt root to the reader and use new paths for the
two outputs. The comparator's fitted-KL exclusion remains in the ledger.

The [Ada CPU scaling renderer](../../../benchmarks/linux/ada-embedding-core-scaling-20261214/publication/README.md)
builds the replacement tables for `tab:scale-tsne` and `tab:scale-umap`
once all 648 tasks in the new sweep have terminal evidence. The bundled
Ada receipt replay below reproduces the tables carried in this edition.

## Evidence outside the numbered displays

- Section 6.4 quotes the resident CPU timings and RSS from the
  [Ada receipt replay](evidence/ada-scaling-s7/README.md).
  Run `bash replication/evidence/ada-scaling-s7/replay.sh`
  with the bundled source page to verify those measurements.
- The [flow18 example](../../../benchmarks/worked-example-flow18/README.md)
  downloads the verified public FCS and class dictionary, then regenerates
  the output and unnumbered plot in Section 4.
- The historical synthetic layout-merging figure is a numerical example in the
  supplement.
  Its source is `companion/provenance/runs/20261125-jss-layout-merge-synthetic-a1/manifest.md`
  and its local evidence copy is
  [clustering-example.md](supplement-evidence/clustering-example.md).
- The previous supplement's fixed-allocation Deep1B 50M workflow clock
  remains in the companion archive. Figure 6 uses the separate fit clocks.

An independent rerun requires the locked input files, package and native
library provenance, original hardware route and a new set of run receipts.
Keep those reruns distinct from regeneration of the published figures and tables.
