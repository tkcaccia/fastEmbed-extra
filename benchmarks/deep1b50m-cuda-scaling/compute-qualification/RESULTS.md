# One versus two RTX PRO 6000 Blackwell GPUs on Deep1B

The first 1,000,000 stride-ten rows have 96 float32 features. All three
timing rounds used the same input. Each round rotated the order of the
three CAGRA configurations. All embeddings used the same saved result of
the first one-card KNN call. The following times are medians across the
three rounds. They include required setup inside each call and exclude
the subsequent audits. The embedding times exclude KNN.

| Resident computation | One GPU (s) | Two GPUs (s) | One-card time divided by two-card time |
| --- | ---: | ---: | ---: |
| CAGRA, reference split between cards | 24.080 | 13.448 | 1.79 |
| CAGRA, complete index copied to both cards | 24.080 | 22.679 | 1.06 |
| PCA, two components | 0.765 | 0.696 | 1.10 |
| t-SNE, two updates | 0.338 | 1.271 | 0.27 |
| UMAP, supplied start and CPU fuzzy graph, five epochs | 6.700 | 7.178 | 0.93 |
| UMAP, CUDA fuzzy graph and diffusion start, five epochs | 1.385 | 2.286 | 0.61 |

These are comparisons of device count within the candidate builds. They
cannot establish speed changes from a previous release or predict full
t-SNE and UMAP schedules. The PCA and embedding calls are short, so
the monitor has few samples in some stages. Its VRAM totals include
both visible devices, even when only one processes a particular call.
The same R process keeps the data and GPU contexts between calls.

## How work was divided

**Nearest neighbors.** Splitting the reference let both GPUs build their
indices concurrently. Median index construction took 10.43 s. Both
cards then searched a million queries against their own partitions.
Search and merging took 3.03 s. Building one full index instead took
20.93 s. Copying its 512 MB payload took about 0.014 s. Splitting
the queries 503,808 to 496,192 reduced the query phase to 1.76 s,
which saved less than the extra construction time. The faster full
self-search kept the reference split. Its sampled peaks were 5.25 GiB
of process RAM and 4.08 GiB of simultaneous device memory across the
allocation. The replication candidate reached 5.43 and 4.55 GiB.

Each round used the same 128 screening and 128 held-out queries against
all one million references, excluding the query itself. Both recall@30
scores exceeded 0.99 in all configurations. The split reference returned
1.0000 and 0.9995. Replication returned 0.9919 and 0.9997 to 1.0000.
Reusing the same evaluation queries across rounds limits the statistical
interpretation of these differences.

**PCA and t-SNE.** Each GPU processed 500,000 rows for both covariance
and projection. Each t-SNE card processed 15 million directed edges.
The one-card and two-card optimizers use different execution paths.
The maximum relative difference in t-SNE displacement was 0.0000234
after rounding upward. The global FFT still runs on the first card.

**UMAP.** Each workflow visited 57,560,230 edges across five epochs.
The two GPUs handled 28,768,655 and 28,791,575 visits. The short layouts
agreed exactly between device counts within each workflow. With a common
supplied start, the optimizer alone fell from 0.304 to 0.245 s. That
gain was too small to improve the whole call. With a newly computed
diffusion start, initialization rose from 0.019 to 0.535 s. Graph
preparation and starting coordinates differ between the workflows, so
the table cannot isolate an effect of graph construction by comparing
the two UMAP rows.

## Provenance and acceptance

The [two-card job](https://huggingface.co/jobs/tkcaccia/6b2ae311b24e6835cb602e8e)
used faissR 0.1.3 and fastEmbedR 0.2 with local changes. The source
archive SHA-256 was
`7b0d5e4ab09b1d239582c10ed10cc96e52b8413b11db5647f5826448992ff39e`.
The runtime receipt SHA-256 was
`33ca1588d9c6a5660743e81673a79b3da0092142426326e0fd6f42ea7067440a`.
The test bundle SHA-256 was
`6d5819d78b876aec9464e3a31014401c06a7e77f51eb8f64955f2c40f9bfcab7`.

The worker exited with status zero and the monitor found no remaining
GPU contexts. The records include all three rounds, the initial 131,075-row
check, weighted and uniform t-SNE controls and the two- and three-dimensional
UMAP checks with reversed device order. The enclosing job exited with
status one after writing and verifying the archive. Bash reported a
`pop_var_context` error in the exit handler. The archive downloaded from
private storage matched the digest printed by the worker,
`3e3131d17e095485d1c6a517ea9291a4dc0cb901a6e177ec96f2949672e5402c`.
The independent [audit](analyze-warm.py) found no missing or failed checks.
The replacement [publisher](publish_worker.py) passed offline tests.
It has not been exercised on a paid allocation.

The local follow-up changes the default to the explicitly measured
sharded route and rejects missing or unknown distribution records.
The cloud run predates this dispatch change and selected both two-card
routes explicitly. No faster full embedding or production release is
claimed.
