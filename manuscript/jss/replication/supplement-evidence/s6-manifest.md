# Table S5 and Figure S1 · Fuzzy and binary UMAP on USPS

CPU Slurm job 1690308 completed on two bound physical cores of an
Intel Xeon Gold 6442Y. The image and package identities are in the
evidence directory. The two modes used the same exact Euclidean
30-neighbor graph for all 11,000 rows and the same default 200-epoch
schedule. Input loading and KNN construction precede the call.
The two seed-41 warm-ups ran before the five measured pairs
(seeds 42–46). Fit order alternated across pairs. Each fit used a
fresh R process. The whole returned layout was checked for finite
coordinates. Quality used 2,000 fixed evaluation rows, 200 per digit.
The two seed-42 layouts contain all 11,000 vectors and digit labels.
RSS is the process high-water mark through the call and includes its
setup. Independent quality scoring and writing plots occur after the
call.

## Input

The 11,000 row USPS input comes from the USPS data bundled with
`Rdimtools`. Read `data("usps", package = "Rdimtools")` and use
`float::fl(as.matrix(usps$data))` and `factor(usps$label)` in the
original row order. Use the prepared `USPS_float32.RData` file for
the original byte-level archive check. To validate a reconstruction
independently of RData serialization, write the column-major
float32 bit patterns (`as.integer(slot(x, "Data"))`) in little-endian
32-bit words and append the digit labels as little-endian 32-bit
integers. The resulting file must match
[input-canonical.sha256](../../../../provenance/runs/20261127-usps-umap-graphs-a1/input-canonical.sha256).

## Reproduce Table S5 and Figure S1

From the repository root, run the following commands. The first needs
only Python 3.10 or newer. It verifies the archive, including both
warm-ups, and calculates the six medians per mode from seeds 42–46.
The 4.41-fold difference is the median of five within-seed ratios of
binary to fuzzy call time. The modes can have different spectral
starts and numbers of optimizer updates even with the same input
neighbors and epoch count. This ratio describes the USPS workflows.

```sh
python3 -B benchmarks/publication-20270102/verify.py
src=manuscript/jss/replication
python3 -B "$src/render-supplement-usps.py" "$src/supplement-evidence/usps-source-page.pdf" supp-usps-umap.pdf --page 1
```

The second command reproduces the two seed-42 panels from the
[archived page](usps-source-page.pdf). It requires Pillow, ReportLab
and Poppler's `pdftoppm`. We reproduced the
[published PDF](../../figures/supp-usps-umap.pdf) byte for byte with
Pillow 9.0.1, ReportLab 3.6.8 and Poppler 22.02.0 on Linux. This
step reuses the plotted points. It does not rerun UMAP.

## Repeating the fits

The [R script](../../../../provenance/runs/20261127-usps-umap-graphs-a1/fit.R)
prepares the exact graph once and uses it in all twelve calls. The
[Slurm launcher](../../../../provenance/runs/20261127-usps-umap-graphs-a1/run.sbatch)
records the original execution order, site-specific input paths and
container checks. A fresh run requires the
[recorded package versions](../../../../provenance/runs/20261127-usps-umap-graphs-a1/source-lock.tsv)
and a local computing environment. The archive includes the
[layout hashes](../../../../provenance/runs/20261127-usps-umap-graphs-a1/layouts.sha256)
and omits the two coordinate exports. The original job manifest inside
the archive uses historical paths. Use the commands above
for this checkout.
