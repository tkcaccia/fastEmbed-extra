# Historical numerical checks

An earlier supplement grouped these checks under Table S5. In the
[January edition](../manuscript/jss/replication/replay-map.md), Table S5
reports the [paired fuzzy and binary UMAP fits on USPS](../manuscript/jss/replication/supplement-evidence/s6-manifest.md).

| Check | Replay or rerun code | Evidence |
| --- | --- | --- |
| Fuzzy UMAP graph on 2,000 MNIST rows | [Shared-neighbor reference comparison](shared/benchmark_reviewer_validation.R) | The original case output for the stated edge and weight agreements has yet to be located. |
| Compact t-SNE affinity | [openTSNE reference calculation](shared/reference_opentsne_affinity.py) | The [retained MNIST aggregate](../results/aggregate/tsne_affinity_agreement_vs_python_opentsne_all.csv) gives Jaccard 1, Pearson 0.999999962 and Spearman 0.852039455. The original maximum absolute weight difference is absent from that aggregate. |
| CPU and CUDA UMAP | [Matched-neighbor validation runner](linux/jss-review-validation/common/run_validation.R) and [metrics](linux/jss-review-validation/common/common.R) | Individual records for the reported 33 pairs have yet to be located. |
| Float32 and double interfaces | [Source-locked CPU component check](../provenance/runs/20261125-jss-tsne-component-cpu-a2/manifest.md) | The retained fixture checks t-SNE components against a float64 oracle. The original paired public-interface outputs have yet to be located. |

This index preserves the distinction between recovered results, runnable
checks, and historical values that still need direct evidence.
