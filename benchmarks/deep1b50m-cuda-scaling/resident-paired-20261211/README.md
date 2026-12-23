# 11 December resident Deep1B 50M comparison with supplied starts

[The current Figure 6](../resident-current/README.md) uses only the four cuVS
KNN measurements from this study. Its embedding times include initialization.

The publication map identifies the eligible timing and memory results.
Historical filenames retain the original figure number.
[Publication benchmark map](../../publication-benchmarks.csv)

The [timing and scaling analysis](ANALYSIS.md) explains the measured clocks, the memory trade-offs and the RAPIDS comparison.

The recorded campaign compares the source-locked package revisions with
RAPIDS cuVS and cuML 26.12.00. The locked revisions, runner archives and
per-allocation launch receipts identify each attempted cell. The input is
the first 50,000,000 rows of the fixed stride-ten Deep1B selection with 96
float32 features, verified against the existing input digest. Fit workers use
eight physical CPU cores. Source repairs and allocation retries get fresh
receipts and do not overwrite a previous result.

| Operation | fastEmbedR and faissR | RAPIDS cuVS and cuML |
| --- | --- | --- |
| Self-KNN | Resident CUDA CAGRA NN-descent | Resident cuVS all-neighbors NN-descent |
| PCA | CUDA covariance and rank-two projection | cuML PCA and Dask cuML PCA |
| t-SNE | CUDA FFT on 1, 2, 4 and 8 RTX PRO 6000s | cuML FFT attempt on one RTX PRO 6000 |
| UMAP | Resident fuzzy UMAP | cuVS graph preparation with the allocation's device count, then one-GPU cuML fuzzy UMAP from the saved graph |

The scaling study uses the NVIDIA RTX PRO 6000 Blackwell Server Edition
96 GB model throughout, with one, two, four or eight cards. Each figure row
shares a single logarithmic axis range across the four operations.
The actual layout device count comes from the worker receipt. cuML UMAP
uses one layout device after its multi-GPU graph workflow.

KNN compares all 50M rows against the same input and uses 30 non-self
neighbors. The 128 exact-reference queries include a fixed 64-query holdout.
The t-SNE and UMAP clocks start with a supplied graph and exclude KNN search.
fastEmbedR t-SNE loads a pre-generated random layout, with no PCA fit in
its clock. Both UMAP arms use the same pre-generated random coordinates
for 200 fuzzy epochs. Their reported times include loading the initializer
and exclude its generation. The plotted cuML clock adds graph and initializer
loading where applicable. Dask PCA adds data distribution and result
collection. Worker wall clocks and raw fit clocks are also retained.
The t-SNE fits use 250 early-exaggeration iterations and 500 ordinary
iterations, with seed 42, perplexity 30 and two coordinates. The cuML fit
uses its internal seeded random initializer.
The graph identity, detected recall, all-row coordinate audit and quality on
the fixed 2,000-row sample are recorded for each applicable case.

Host RAM is the sampled peak worker process-group RSS. Aggregate VRAM is
the maximum simultaneous sum of device-memory samples. Per-card VRAM is
the largest sampled peak on any participating card. The measurements
include fit setup and output handling at worker scope. Both toolchains warm
up through a 1M-row structural route. File staging and export are outside
fit work. Resident fits hold their input or graph in RAM or GPU memory.

The RTX PRO 6000 baseline receives a fit and quality check before
interpreting any device scaling. Terminal, failed, ineligible and unmeasured
cases are distinct. The project budget is US$104. The maximum reconciled reservation,
including the one-card retry and startup cushions, is US$102.93. This
reservation is a ceiling. Provider runtimes and any measured charges are
separate records.

The first one-card native RTX run passed its KNN, PCA and t-SNE worker
audits. The wide fuzzy UMAP graph was rejected before its optimizer started
by the generic resident budget estimate. The one-card retry retains the
same package commits and resident graph and optimizer mathematics. It uses
a scoped memory estimate for wide float32 CSR, with graph construction and
optimization allocations modeled separately and the same 70% admission
rule. At 50M rows this estimates 62.87 GB. The other GPU counts used the
original estimate on larger host allocations. The run receipts distinguish
the retry and the audited PCA and t-SNE workers from the original allocation.

The one-card cuML t-SNE retry uses the same pinned RAPIDS worker,
RTX model, data, rank width and 750-iteration schedule. Its receipt
is separate from the original one-card RAPIDS KNN, PCA and UMAP runs.
An allocation failure is marked as a capacity result with timing and memory
fields blank.

Use the [verification and rerun guide](RUN.md) to inspect the exact source,
replay Figure 4 from the saved receipts, or locate the reviewed launch specs
and build dependencies.
