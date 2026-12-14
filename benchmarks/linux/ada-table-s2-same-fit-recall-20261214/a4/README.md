# Bounded Ada Table S2 replay

The A4 cohort uses the same 462 planned resident CPU fits, 154 groups,
datasets, method settings and fit controls as the published A3 recipe.
It binds the verified Ada CPU overlay from build 1758656 and the original
A2 inputs verified by job 1758197. Ada jobs 1758663 and 1758664 are the
qualification array and its receipt gate. Those IDs record the start of
the cohort.

## Reproduce the deployment controls

From the repository root, use a new output directory outside the checkout.

```sh
checkout=$(pwd -P)
python3 -B benchmarks/linux/ada-table-s2-same-fit-recall-20261214/a4/prepare.py \
  "$checkout" /absolute/new/local/a4-stage
(cd /absolute/new/local/a4-stage && sha256sum --check --strict TRANSFER.sha256)
```

The recipe verifies the public A3 replay, applies the release patch and checks
every output against the deployed seal. The launch controls retain their
recorded Ada paths. Regenerating them is an offline operation. The staged
`README-release.md` explains qualification, queue continuation and reporting.
Reusable runtime build steps are documented in the [bundled CPU Faiss
recipe](../../ada-table-s2-rerun-20261211/bundled-faiss/README.md). The sealed
base image is reused with the exact package commits below.

| Package | Commit |
| --- | --- |
| gpuinfo | `a1122acf1cdf59c2fb2e19283353f3231d85bde3` |
| faissR | `aac6cbeabaae71bd76305e07188645826a3b184d` |
| fastEmbedR | `dca5f58acdc5a764294486f4152c59d3024073c0` |

| Code, input or runtime record | SHA-256 |
| --- | --- |
| A4 `TRANSFER.sha256` | `611dac35940a1f1b8d5fa8559cd05e2b823c8f38e138f684fa2e017f3c43b914` |
| A4 fit controls before launch | `fc6f0a7049bb4d580db48cb51b3fac088d457de8281ae67502ddc4380457f2c6` |
| A4 report controls | `dbdfd1ce3eb275980d323897c1dbc2f0b0fe4a10bcf578d93da00749eccc8460` |
| A4 package source lock | `1696a700aee7607c4eb2b9dfac908785ac24f13a50794e740f6d0c4432690ddd` |
| Unchanged 462-fit plan | `24e3d495ee12954004bad36e69979b71a8261487a35b574eb614429c3b094c8c` |
| Unchanged 154-group plan | `ea6b40f1f8dd214f2804fdd1495aa75efdd3a0c1be7ff3c817ec2399a2277633` |
| Unchanged original input manifest | `5bf71bbb2110eb2b68f90d6ecfae0268ce8e30128639f8f02ab617367ea1cedb` |
| Ada job 1758197 input verification seal | `c921bd2ce590ce655bb9f348a3172fcea3fe08d67ecdffc27cf5a4b5971df69e` |
| Ada job 1758197 input fingerprints | `24c782a33f180c8b21dddc16c7a22b999f10e8177195b1f399706988e07b945a` |
| Independent Macosko exact-reference queries | `75df246bcefd8ebd1a1584e6f4e624a941a6be28d2fffbc381dcca8991d4b229` |
| Ada job 1758656 runtime checksum manifest | `6318b600b62a9e184f92a13c576b837849ced49887a9280c5d2e909fdc0a815a` |
| A4 read-only CPU overlay | `5ed2b0838805946773a2a72fb0253ee489452b7ef0676e54924106e16435c12c` |
| Unchanged base Singularity image | `15b600745f2ed6faba08ac0ade385ba718c54c4480e99d8bc2eefb75e2eade50` |

The launcher appends the actual overlay binding to the fit controls on Ada.
The table records the original deployment checksum, before that append.
The dataset files and runtime image reside on Ada. Every scientific fit,
large input or image hash, and terminal report uses a Slurm allocation.

Set `TZ=UTC` when invoking the sealed Ada launcher. The overlay stamp in
the recorded binding includes the time zone. On an Ada login node in SAST,
the same file's timestamps otherwise render differently and the
continuation refuses the binding. To continue the existing A4 cohort
with a window of at most six groups, use the deployed paths:

```sh
root=/scratch/firenze/NN/benchmarks/ada-table-s2-dca5f58-aac6cbe-20261214
runtime=/scratch/firenze/NN/benchmarks/ada-cpu-dca5f58-aac6cbe-20261214/runtime-results/build-1758656
inputs=/scratch/firenze/NN/benchmarks/ada-table-s2-bundled-20261214-a2/comparator-inputs
TZ=UTC python3 "$root/runtime/submit-benchmark.py" --continue \
  "$root" "$runtime" "$inputs" --window 6
```

The launcher checks free queue slots under the existing reserve and adds
the dependency on the last submitted array. Job 1758830 admitted groups
65–70 under this invocation.

## Manuscript outputs

Use the [common comparator renderer](../../../../manuscript/jss/replication/prepare-ada-table-s2.py)
after the dependent report finishes and all assignments are accounted for.
Provide the sealed campaign and the verified build source lock.

```sh
python3 -B manuscript/jss/replication/prepare-ada-table-s2.py \
  --campaign "$COMPLETED_A4_CAMPAIGN" \
  --verified-source-lock "$VERIFIED_A4_RUNTIME/source-lock.tsv" \
  --output "$NEW_LOCAL_OUTPUT"
```

| Manuscript item | Report data and generated artifact |
| --- | --- |
| Article Figure 4 | t-SNE comparisons from the audited fit report, `figures/comparative-cpu-tsne.pdf` |
| Article Figure 5 | Fuzzy and binary UMAP comparisons from the same report, `figures/comparative-cpu-umap.pdf` |
| Supplementary Figure S2 | PCA comparisons from the same report, `figures/comparative-cpu-pca.pdf` |
| Supplementary Table S2 | All resident CPU comparator times and recorded limits from the same report, `replication/supplement-s2.tex` |

The public command stages the audited figures, table fragment and evidence
without requiring the manuscript sources. To also stage the companion prose
changes, add `--manuscript-source-dir "$AUTHOR_JSS_SOURCE"` and supply the
directory containing the current `results.tex` and `supplement-body.tex`.

The figures order datasets by row count and break ties alphabetically. The
published numbers retain their current cited evidence until this cohort has
a verified terminal report.
