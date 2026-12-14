# Complete the eleven-data-set resident CPU disposition audit

The final FlowRepository scikit-learn t-SNE case used seed 44, four
bound CPU cores, and a 64,000 MiB Slurm allocation. The fit-start
marker, 7,200-second watchdog receipt, and Slurm exit 124 identify a
fit timeout. The worker had no measured complete-fit time or layout.
The earlier whole-process timeout remains in the ledger.
[Earlier attempt and restart identity](../20261126-jss-ada-flowrepository-sklearn44-launch-a45/manifest.md)

All 462 planned seed assignments now have an audited disposition.

| Disposition | Assignments |
| --- | ---: |
| Eligible timing | 422 |
| Reached the 7,200-second fit watchdog | 14 |
| Historical result above the fit limit | 7 |
| Slurm memory limit | 10 |
| Skipped under the one-hour repetition rule | 9 |

The completion check found zero unresolved assignments and zero
method/data-set identity mismatches. The cohort has 138 three-seed
timing groups and three groups with one observation under the
repetition rule. The CPU timing panels retain unavailable quality
or recall observations and distinguish R workflows from direct
Python fits. The separate CUDA cohort requires its own qualification.

## Replay

From this directory, run `bash replay.sh OUTPUT` with Python and
Matplotlib available. `OUTPUT` must be a new directory. The replay
runs the publication completeness check and regenerates S2 and all
three CPU figures. Compare the output `seed-cases.csv`,
`method-cells.csv`, and `completion-audit.csv` against the copies
in this record. Compare the generated `cpu-runtime-table.tex` and
`cpu-runtime-tsne.pdf` with `table-s2.tex` and `figure-tsne.pdf`.
The PCA and UMAP figures reproduce the earlier panel bytes.
[Previous figure and layout audit](../20261126-jss-ada-imagenet-terminal-a44/manifest.md)

Both PDFs were rebuilt with Tectonic 0.17.0 and its cached bundle
with `SOURCE_DATE_EPOCH=1795690000`. Inspect article page 16 and
supplementary pages 4 and 6. The compact auxiliary archive supplies
the matching LaTeX labels. With the two PDFs and auxiliary files
together, run `python3 -B manuscript/jss/analysis/build_replication_index.py
BUILD --check-evidence-files` from the companion root, where `BUILD`
names their directory.
