# Integrated RAPIDS comparison in Section 6.5

The article discusses this eight-GPU call separately from
[Figure 6](../../../manuscript/jss/replication/figure6-current/README.md).
The plotted fastEmbedR times include initialization. The four plotted
cuML UMAP calls each used one fitting GPU and supplied starting coordinates.
The integrated call also used a supplied start and includes KNN.

One [eight-card run](https://huggingface.co/jobs/tkcaccia/6b2ae2f8b24e6835cb602e6a)
of RAPIDS cuML 26.12 completed 200 UMAP epochs on 50 million Deep1B
vectors on 22 December 2026. All 50 million coordinate pairs were finite.
The integrated call took **1,382.39 s**. This was **42.20 s (2.96%)**
less than the sum of the earlier separate RAPIDS calls. The historical
faissR and fastEmbedR total was 45.24% shorter than the integrated time.
A single result at eight GPUs cannot establish a scaling curve or
distinguish a 3% change from run-to-run variation.

| Resident workflow on eight RTX PRO 6000 Blackwell GPUs | KNN + UMAP (s) | Peak host RAM (GiB) | Peak simultaneous VRAM (GiB) | Largest card peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 11 December, faissR and fastEmbedR | 757.04 | 110.92 | 56.05 | 7.02 |
| 11 December, separate cuVS and cuML calls | 1,424.59 | 223.59 | 70.73 | 70.73 |
| Integrated cuML, internal NN-descent | 1,382.39 | 213.61 | 241.79 | 70.79 |

The historical timings add 510.010 and 247.028 s for the R packages,
and 1,161.438 and 263.153 s for RAPIDS. Each historical memory column
uses the greater of the two workers' recorded peaks. The new single
process uses the same feature and supplied-layout hashes, software
versions and UMAP settings as the RAPIDS comparison. The supplied start
excludes spectral initialization. The new clock includes loading the
start and one synchronized fit from raw vectors, including internal KNN
and fuzzy graph construction. It excludes input staging (44.72 s),
generating the supplied layout (0.56 s), and output and quality checks.
Elapsed provider runtime was 1,451.42 s. The comparison does not
isolate a change to one kernel. The earlier graph handoff and the
integrated internal graph have different memory and timing boundaries.

The integrated call exposes no synchronized boundary between search and
optimization. We report its total time.

## Embedding quality and scope

The independent verification recomputed both scores after checking
the complete 19.2 GB feature payload and 400 MB coordinate payload.
Both comparisons rank neighbors within the same fixed 2,000 rows.

| Workflow | Trustworthiness at 30 | Neighbor preservation at 30 |
| --- | ---: | ---: |
| 11 December, fastEmbedR | 0.81891 | 23.830% |
| Integrated cuML | 0.85573 | 27.225% |

The integrated result scored higher on both measures in this comparison.
The two workflows use their own approximate graphs. These observations
cannot attribute the quality difference to the optimizer alone. The
previous separate RAPIDS fit has no recorded neighborhood scores.
The internal directed neighbors were not exposed for an exact KNN recall
audit. The fuzzy graph contained 2,599,136,008 directed entries with
finite weights. Its edges cannot substitute for the search result.

## Reproduction

Follow the [runner instructions](README.md) and check the original
[December 11 comparison ledger](../resident-paired-20261211/figure4-resident-rtx.csv).
The worker bundle SHA-256 was
`2ea0aadcd2bfced2d3cd4f0520dae60e67ea8f323cd4b1b347efc74d2c43bdb7`.
The saved coordinates had SHA-256
`46e66c9da944a8ed94ab50a17b300252f115be0ea97bc3999ef744c6b81d7dff`.
