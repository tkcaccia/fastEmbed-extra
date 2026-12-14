# Input crosswalk for article Table 5

The 11 resident CPU input preparations and the 11 archived paired CUDA
input manifests agree on the dimensions published in Table 5. Both
studies specified all observations in their prepared feature matrices.
The counts describe those inputs, including matrices of computed
features or principal components. The [input ledger](inputs.csv) gives
the names of the prepared RData archives, input preparation job IDs,
feature and source hashes where recorded, and the original receipt
locations for each data set.

The labelled row receipts also contain the quality-sample flag. Their
hashes match for MetRef, where both studies evaluated all 873
observations. The other ten receipt hashes differ. The CPU intake used
1,440 COIL20 and 2,000 ImageNet evaluation rows. The paired CUDA study
used 500 and 1,000, respectively. Eight further receipts have different
hashes at the same sample size. The historical CUDA
receipts identify the source archive and dimensions. The archived
manifests do not record a feature-payload hash, so equality of prepared
feature bytes across studies remains unverified.

## Rebuild the input table

The script checks the [CPU intake](../20261124-jss-ada-cpu-comparators-a1/manifest.md)
receipts against their checksum inventory and the [paired CUDA archive](../20261125-jss-paired-cuda-quality-a1/manifest.md)
against its recorded digest. From the companion repository root:

```sh
python3 -B manuscript/jss/analysis/render_workflow_inputs.py \
  --table regenerated-workflow-inputs.tex --crosswalk regenerated-inputs.csv
```

The [input preparation code](../../../benchmarks/linux/jss-review-validation/common/prepare_comparator_inputs.R)
reads the prepared `.RData` sources named in the ledger, keeps the full
row order, writes row-major little-endian float32 features and records
the label and quality-row map. A fresh CPU intake uses seed 20261124
and samples up to 2,000 rows without replacement. The [resident Ada
controls](../../../benchmarks/linux/jss-memory-aware-20261124/README.md#resident-ada-comparison)
give the versioned preparation and benchmark commands. To repeat the
fits, use authorized copies of the prepared archives and compare them
with the CPU intake source and float32 checksums. The compact table
replay uses only the checked-in receipts. All eleven data sets are
represented regardless of fit status.
