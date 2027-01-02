# Historical supplement provenance

The table numbers below describe the archived edition. Use the [January replay map](replay-map.md) for current identifiers and measurements.

The numbered items follow first callout order. The [source page records](supplement-evidence/source-page-lineage.md) identify the archived supplement and the bundled page extracts.

| New item | Supplied item | Evidence and limits |
|---|---|---|
| S1 `tab:api` | S1, pp. 1–3 | Current public interface and companion `embedding-methods-and-results-guide.md`. Source-level support stays separate from tested capacity. |
| S2 `tab:cpu-comp` | S2, pp. 4–5 | Companion `benchmarks/linux/ada-table-s2-rerun-20261211/bundled-faiss/evidence/terminal`. The renderer uses the pinned display JSON and completion counts. “Recall cutoff” replaces the old internal status label, with its meaning and affected data set retained. |
| S3 `tab:cuda-comp` | S3, pp. 4, 6 | Replayed all 44 displayed cells from `provenance/runs/20261125-jss-paired-cuda-quality-a1/receipts.tar.gz`. Forty-three timings are eligible. FlowRepository cuML t-SNE returned invalid fitted KL. The original archive validator confirmed every displayed cell against the supplied PDF. |
| S4 `tab:protocol` | S4, pp. 4, 7 | Companion `benchmarks/linux/jss-review-validation/common/workflow_parameter_contract.csv` and the original schedules. Primary new controls remain separate from historical requested and resolved parameters. |
| Named data subsection | S5, p. 8 | The dimensions move to main Table 1. `datasets.tex` gives acquisition and preparation provenance from the companion and dataset references. |
| S5 `tab:numerical` | pp. 7–8, 9–10 | Selected compact affinity, fuzzy membership, CPU–CUDA layout and number-format checks from the supplied numerical-validation section. Metrics retain their per-study scope. |
| S6 `tab:usps` | S6, pp. 8–9 | Verified five paired resident CPU repeats from companion `provenance/runs/20261127-usps-umap-graphs-a1/manifest.md`. All reported cells retain their original metric sample and timing denominator. |
| Figure S1 `fig:usps` | Figure S1, p. 9 | Both exact published seed-42 panels cropped at matching axis limits from the supplied PDF. A vector panel-title and enlarged digit key were added. This is figure replay, with no coordinate generation. |
| S7 `tab:scale-tsne`, S8 `tab:scale-umap` | S7, p. 11 | Supplied table with 432 time and RSS values already backed by the companion replay under `manuscript/jss/replication/evidence/ada-scaling-s7`. The renderer splits the existing verified cells into method-specific tables and preserves one-repeat exceptions and the 40-core binding/32-worker UMAP flag. |
| Figure S2 `fig:pca` | Article Figure 8 | Companion `benchmarks/linux/ada-table-s2-rerun-20261211/bundled-faiss/evidence/terminal`. Reuses the verified rank-two resident CPU PCA timing figure for eleven inputs. The caption identifies the 33 eligible cells, each with three passing seeds, and the callers' distinct timing scopes. |
| S9 `tab:cluster-comp` | S25, p. 32 | Companion `coil20_pca_cluster_b0eafdb_1620856_metrics.json`; verified PCA, Louvain and Leiden medians with common-graph quality. Distinguishes rank-30 diagnostic from the rank-two scaling design. |
| Numerical layout-merge example | Historical supplementary Figure S2, pp. 32–33 | Companion `provenance/runs/20261125-jss-layout-merge-synthetic-a1/manifest.md` backs original 18-vertex example, positive pair and linked negative control. The present supplement expresses the verified thresholds and outcomes in words and numbers. |

The old S8 input-coverage table, S10–S19, detached attribution and S27
are retired from the supplement. Old S20–S23 are not repeated. The reported
scientific scope is the retained evidence, with companion artefacts available
for excluded or duplicated historical results. In particular, the old
fixed-allocation 50M S27 clock is not combined with the GPU-scaling figure.

## Replay from retained data

From the source directory, regenerate the editable numerical panels from the
bundled source pages and compact evidence:

```sh
python3 -B replication/build-supplement-tables.py
python3 -B replication/render-supplement-usps.py \
  replication/supplement-evidence/usps-source-page.pdf \
  figures/supp-usps-umap.pdf --page 1
```

The CSV for S3 was regenerated using the existing companion validator and
original archive. Full raw data, site paths, process and worker IDs stay in
the research replication records and are excluded from the scientific text.
