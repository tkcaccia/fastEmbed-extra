# Dataset acquisition and local layout

## Expected object format

Each benchmark dataset lives in its own local directory:

```text
Data/<dataset>/<dataset>.RData
Data/<dataset>/<dataset>_float32.RData
Data/<dataset>/MATERIALS_AND_METHODS.md
```

The standard R file should define `dataset`, a list with:

```r
dataset$data    # samples by variables matrix
dataset$labels  # vector/factor of length nrow(dataset$data)
```

The float32 companion is used only by fastEmbedR paths that accept
`float::float32`. Reference R packages must load the ordinary R matrix rather
than a converted float32 object. Generated KNN, PCA, Python NPZ, and validation
objects belong under `fastEmbedR-input/`, never under a replicate result
directory.

## Publication panel

| Dataset | Redistribution in this repository | Acquisition/preparation rule |
|---|---|---|
| COIL20 | No | Download from the Columbia Object Image Library provider or another source whose terms permit your use; record image preprocessing. |
| USPS | No | Load the 11,000 images and 256 pixel values per row from `Rdimtools::usps` in the original order. The OpenML release has a different row count. See the [input check](manuscript/jss/replication/supplement-evidence/s6-manifest.md). |
| FashionMNIST | No | Download from the Zalando Research release; retain source checksums. |
| MNIST | No | Download the official IDX files or an equivalent documented public mirror; benchmark flattened 28 by 28 images. |
| MetRef | No | Load from the KODAMA R package and apply the documented zero-column removal, normalization, scaling, and donor-label procedure. |
| flow18 and mass41 | No | Use the [opt-SNE marker table download helper](benchmarks/worked-example-flow18/README.md). Obtain labels and preprocessing metadata from the dataset release when needed for a benchmark. |
| FlowRepository FR-FCM-ZYRM | No | Obtain from FlowRepository accession FR-FCM-ZYRM under its access terms; record channel selection and transformation. |
| Tabula Muris | No | The benchmark used the legacy Seurat droplet/FACS Figshare release (DOI 10.6084/m9.figshare.5821263.v1): 100,102 retained cells, PCA50, and 32 tissue labels. The 70,118-cell Bioconductor `TabulaMurisData` droplet resource is a different preparation. Record QC, normalization, feature selection, PCA, and labels. |
| Macosko2015 retina | No | The [GSE63473 study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63473) supplies the original data. The analysis used 44,808 rows and 50 PC scores. The original export did not fully record normalization and feature selection, so a new PCA may differ. |
| ImageNet features | **Restricted** | The user must obtain ImageNet under ImageNet's terms and generate or lawfully obtain the documented feature representation. Do not upload images, labels tied to restricted files, or derived feature matrices unless redistribution is expressly permitted. |

The [input records](provenance/runs/20261125-jss-workflow-inputs-crosswalk-a1/inputs.csv)
give the dimensions and digests for these eleven matrices. Verify the
provider terms before downloading or redistributing any dataset.

## Deep1B

The separate [Big ANN Deep1B base](https://big-ann-benchmarks.com/neurips21.html)
has one billion rows and 96 float32 values per row. For Figures 2 and 3,
take every tenth base vector in the recorded order and use the first
1, 2, 5, 10, 20 and 50 million rows of that selection. Search within
each subset. At each size, both workstations reuse the same rank-30
lists and exclude that search from the embedding time. The
[workstation guide](benchmarks/publication-20270102/README.md)
describes the comparison. The billion-row demonstration uses the entire
base with its own graph.

## Dataset identity

For every local file, record at minimum:

```bash
sha256sum Data/<dataset>/<file>
```

or on macOS:

```bash
shasum -a 256 Data/<dataset>/<file>
```

The benchmark manifest should also store `nrow`, `ncol`, label count, class
count, storage type, preprocessing date, source URL/accession, and the script
commit used to create the file. Checksums verify local identity but do not
authorize redistribution.

## Missing or restricted data

Benchmark scripts must not silently replace a missing dataset with another
matrix. A missing file should produce a dataset-level `unavailable` status and
continue with the remaining datasets. The result row should state the expected
path and acquisition instruction without revealing credentials or restricted
content.

The broader paper-inspired dataset inventory is available in
`data-manifests/paper_benchmark_datasets.csv` and
`data-manifests/paper_benchmark_datasets.md`.
