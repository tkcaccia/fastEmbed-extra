# CPU numerical validation for t-SNE

Ada job 1673986 passed all eight [gates](results/validation_summary.csv)
on Intel Xeon Gold 6442Y with two requested CPUs. This synthetic validation
checks float32 affinities, attractive and repulsive forces, exact KL,
finite differences, FFT-grid convergence, compact-support controls,
and public CPU FFT behavior. All five public pathological cases passed,
including explicit rejection of nonfinite initialization. The CPU FFT
trajectory recorded finite common-affinity KL at iterations 1, 10, 25,
50 and 100.

The exact checks compare native diagnostics with independent float64
reference calculations. The FFT repulsion error fell from
5.8848 × 10⁻⁴ at grid 32 to 9.2137 × 10⁻⁶ at grid 256.
These generated inputs isolate numerical components. The reported
gates used the CPU backend. [Raw measurements](results) ·
[Scheduler accounting](slurm-raw.tsv)

The initial job 1673971 finished the exact-force checks and then
requested the retired public exact-repulsion method. Version a2 uses
FFT for identical-state public starts and trajectory comparisons, and
preserves the separate independent exact-force checks. The failed job
and its partial results are included in the [job receipts](run-receipts.tar.gz).

## Identity and replay

The runtime image SHA-256 is
`9a2e2272f38e62267c8d862c0e7a4ea78c232076d534ab7842fe1ccb8af043cc`.
The [installed source lock](source-lock.tsv) includes the fastEmbedR
base commit and the pre-existing workstation PCA patch. The corrected
validator on [fastEmbedR main](https://github.com/tkcaccia/fastEmbedR/commit/5747ac7190d2f0eb112bf055993d4bc1300adb58)
matches the archived script byte for byte. The validator correction
changes the test tool. The installed runtime used in both jobs has the
same checksum.

Extract [the controls](replay-controls.tar.gz) into a fresh directory.
The R script generates all inputs from seeds 1701 through 1705. On an
ordinary computer with the locked CPU package installed, run the following
from the extracted directory. `OUTPUT` is a fresh results path.

```sh
sha256sum -c controls.sha256
Rscript --vanilla source/tools/validate_tsne_numerics.R \
  --source-root=source --out-dir=OUTPUT --backends=cpu
```

The hardware replay launcher is `run-ada-tsne-numerics.sbatch` in the
same archive. It checks the verified image and package identities
inside the CPU allocation. The [table generator](../../../manuscript/jss/analysis/render_tsne_component_validation.py)
reads the published CSVs and writes the numerical entries in article
Table 3.
