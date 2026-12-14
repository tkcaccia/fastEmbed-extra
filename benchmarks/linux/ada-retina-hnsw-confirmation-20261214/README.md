# Macosko retina HNSW confirmation

This matched experiment supports the separate Retina result in article
Section 6.3. It used the same 44,808-by-50 float32 input in both arms,
three seeds per method, and four physical Intel Xeon Gold 6442Y cores.
The stock packages were fastEmbedR `d648938`, faissR `2952e37`, and gpuinfo
`a1122ac`. Only faissR changed to `aac6cbe` in the revised arm.
Each timed public fit performed neighbor search and embedding.
The independent audits measured 512 exact-reference queries and
neighborhood quality on a separate fixed panel of 2,000 observations.

Ada job `1758572` supplied all 18 audited fits. The earlier attempt
`1758541` stopped before producing a valid time in the stock fuzzy UMAP
fit at seed 44 because its native pilot fell below the selected recall
of 0.99. Later results preserve that failure as a distinct outcome.
The three methods in the successful repeat preserved the recorded
schedules. The archived Table S2 cohort keeps its original source lock
and timings.

## Replay the reported comparison

```sh
sha256sum --strict -c SHA256SUMS
python3 -B report.py
```

The compact [fit audit](fit-audit.json) contains the individual call and
KNN stage times, exact recall summaries, audited process RSS, and quality
scores. It omits feature vectors, coordinates, and neighbor IDs.
The reported quality tolerance uses the paired median within each method.

## Recompute on the original Ada setup

Use the [prepared input and runtime instructions](../ada-table-s2-same-fit-recall-20261214/README.md)
for the stock environment and independent reference. The program that
instruments the exact native result is [included](run-retina-hnsw-comparator.R).
The [original runner](runner/README.md) identifies the sealed candidate
source and prerequisite KNN build and fit receipt. Its Slurm entry point
uses the project-owned Ada paths in that capsule. Restore those controls
or create an equivalent source-locked allocation before rerunning the
paired fits. The original image and input digests identify the exact
environment. The compact replay above can be run without that allocation.
