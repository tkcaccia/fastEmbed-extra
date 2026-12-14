# Replay of Supplementary Figure S6

The generated 18-vertex graph has three six-vertex cliques and
three links between each adjacent clique pair. On the frozen
CPU build, Leiden returns three communities. Layout-guided
merging selects the adjacent pair at connectivity 0.25758
and length ratio 1.00. It rejects the other linked pair at
length ratio 28.77846. The result contains two communities.

The regenerated decision CSV was byte-identical to the
one supporting Figure S6. Poppler 22.02.0 rasterizations
of the published and replayed PDF at 120 dpi were identical.
The replay used R 4.6.0 and one requested CPU core.
The [installation recipe](../../../../provenance/runs/20261125-jss-small-cpu-reproduction-a1/manifest.md)
builds the three package revisions. The source lock, loaded
runtime and compiled library checksums are recorded here.

## Replay

With the frozen CPU installation on `R_LIBS`, run from the
companion repository root. The graph and layout are generated
inside the script.

```sh
run=provenance/runs/20261125-jss-layout-merge-synthetic-a1
work=$(mktemp -d)
(cd "$run" && sha256sum -c SHA256SUMS)
sha256sum -c "$run/controls.sha256"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
Rscript --vanilla analysis/layout_merge_showcase.R "$work/layout"
cmp "$work/layout_pairs.csv" manuscript/jss/figures/layout_merge_synthetic_pairs.csv
"${PDFTOPPM:-pdftoppm}" -f 1 -l 1 -r 120 -png "$work/layout.pdf" "$work/replayed"
"${PDFTOPPM:-pdftoppm}" -f 1 -l 1 -r 120 -png manuscript/jss/figures/layout_merge_synthetic.pdf "$work/published"
cmp "$work/replayed-1.png" "$work/published-1.png"
test "$(sha256sum "$work/replayed-1.png" | cut -d ' ' -f 1)" = "$(cat "$run/raster-sha256.txt")"
```
