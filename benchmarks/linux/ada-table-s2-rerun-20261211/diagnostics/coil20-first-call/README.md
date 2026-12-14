# COIL-20 first-call diagnosis for Table S2

Ada job 1753925 alternated the published image and the current package
overlay on one Intel Xeon Gold 6442Y node. Each arm ran three times in a
fresh R process on the same four physical cores. The original COIL-20
float32 payload and exact CPU Flat L2, with 30 non-self neighbors, were
fixed. The timed direct call included the first use of faissR in its
process. A fuzzy UMAP call followed in the same process.

| Median seconds across three runs | Published image | Current overlay |
| --- | ---: | ---: |
| First complete exact KNN call | 0.676 | 1.481 |
| Native index build | 0.074 | 0.080 |
| Native index search | 0.195 | 0.198 |
| Fuzzy UMAP after the first KNN call | 0.565 | 0.615 |

All six serialized lists of neighbor IDs and float32 distances have the
same SHA-256. The additional time lies outside the native build and search
clocks. The published image uses bundled Faiss. The current overlay links
to the Conda Faiss library and MKL dependencies. The comparison measures
the first-call overhead of these two builds without isolating its cost by
individual library. [Timings](evidence/medians.csv) · [Neighbor digests](evidence/graph-digests.tsv)

The first setup attempt, job 1753913, exited before either call because the
connector had yet to load the R float32 class. The diagnostic loads the
`float` package before reading the input. The run completed with exit 0.

## Repeat the diagnostic

Copy the [runner](runner/) into a new
`/scratch/firenze/NN/benchmarks/ada-coil-knn-*` directory. Submit
`runner/compare.sbatch RECIPE TABLE_S2_RUNTIME_ROOT COIL20_INPUT`
with Slurm, using the [verified build 1753855](../../evidence/runtime-submission.tsv)
and the original admitted COIL-20 input of Table S2. Use the original COIL-20 `workflow_comparators` directory as the input.
Each cell writes the library links, stage timings, and exact graph. Compute
the six graph digests with `sha256sum job-*/[1-6]-*/graph-audit.rds`
from the recipe directory. The companion retains the digest receipts.
