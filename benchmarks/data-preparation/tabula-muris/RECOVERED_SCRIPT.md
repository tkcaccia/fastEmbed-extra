# Tabula Muris preparation recipes

These scripts adapt the recovered June 18, 2026 recipes to accept local
input and output paths. The [preparation notes](MATERIALS_AND_METHODS.md)
describe the original data, filters, scaling, PCA and saved fields.
The input data, old workspace and original benchmark export are external.
Download the legacy Seurat objects from [Figshare](https://doi.org/10.6084/m9.figshare.5821263.v1).
Use a separate, empty writable directory for each recipe's outputs.

## Construct the QC objects

Run from this directory with Seurat, Matrix and ggplot2 installed:

```sh
Rscript generate_qc_from_rstudio_history_20260618.R ROBJ_DIR QC_OUTPUT_DIR
```

The input directory holds the 32 original `.Robj` files. The script writes
the raw merged object and the QC-filtered object to `QC_OUTPUT_DIR`.
The original QC command originated in a timestamped RStudio history.

## Recompute the PCA scores

The adapted working notebook requires Seurat, Matrix, dplyr, irlba, Rtsne
and ggplot2. Supply a QC-filtered Seurat object with accessible RNA counts.
The original benchmark `TabulaMuris.RData` supplies template metadata
and stays separate from the new output.

```sh
Rscript tabula_original_20260618.R \
  ROBJ_DIR QC_RDS PCA_OUTPUT_DIR BENCHMARK_TEMPLATE_RDATA
```

This recipe carries forward the original exploratory plots and t-SNE call.
The exported benchmark object stores the 50 PCA scores and tissue labels.
It does not store those t-SNE coordinates.

## Export a completed PCA workspace

Use SeuratObject and float to export a saved workspace containing
`tabula_seurat_qc` and `pca_data`:

```sh
Rscript export_recovered_pca50_tissue.R \
  WORKSPACE_RDATA EXPORT_OUTPUT_DIR REFERENCE_RDATA
```

If the score matrix has no row names, `REFERENCE_RDATA` is required.
The export compares the scores and tissue labels to the reference before
attaching cell identifiers. If the matrix has row names, the export checks
them against the Seurat cell order, and the reference is optional.

The public scripts were checked for R syntax, command-line help and input
errors. The original prepared benchmark remains the measured input.
The adapted scripts have yet to be rerun on the full dataset.
