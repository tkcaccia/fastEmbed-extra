# Historical Table S2 rerun on UCT Ada

This directory documents the 11 December comparison. The January edition
uses the [later A4 cohort](../ada-table-s2-same-fit-recall-20261214/a4/README.md)
for Table S2 and Figures 4, 5 and S2. Its [summary](../../publication-20270102/summaries/cpu-comparison.csv)
contains 144 eligible timings across 154 configurations.

The [bundled-Faiss rerun](bundled-faiss/README.md) uses the verified native CPU build. Its job ledger records the corrected qualification, full comparison, and slowdown audit.

This campaign repeats the resident CPU comparison on the same eleven complete
data sets with the published 14 method or mode definitions. The 462 planned
seeds are 42, 43, and 44 for each of 154 method–data-set combinations.
Each fit has four bound physical cores, 64,000 MiB of allocation RAM,
and a 7,200-second fit budget. If seed 42 passes and takes more than an
hour, the plan records the other two seeds as policy skips.

The workers load the original float32 values before the timed calls. For
comparators that require double-precision input, conversion happens before
the clock starts. R public calls, the Rtsne workflow with PCA, and direct
Python estimator fits retain their different timing scopes. The t-SNE
protocol uses the original 250 plus 750 iterations. The fastEmbedR t-SNE
and UMAP workflows include internal neighbor search and any duplicate-aware
repair. The workers record the resolved settings, stage times, and GNU
time whole-worker peak RSS. They audit all coordinate rows and labels
before retaining compact receipts and deleting node-local temporary outputs.

## Source and inputs

The [external-Faiss source lock](runtime/source-lock.tsv) pins the
gpuinfo, faissR, and fastEmbedR commits for the first rerun. Its fresh
CPU-only overlay used the original [comparison image](runtime/base-image.tsv)
with unchanged comparator libraries, R 4.6.1, Python, and FIt-SNE.

The [historical input crosswalk](inputs/original-inputs.csv) provides the
exact normalized float32 payload and labeled row digests. The input job
also checks the two prepared quality files against the passing seeds in
[the old baseline](inputs/baseline-cases.csv). The validated receipts
compare inode, byte extent, and timestamps across Ada nodes. Device IDs
are node-local on this shared filesystem.

## Recorded setup for the first rerun

The [verified bundled-Faiss recipe](bundled-faiss/README.md#build-and-submit)
uses the same input, case and report controls. The setup below records the
earlier external-Faiss attempt.

Stage `runtime/`, `inputs/`, `runner/`, and `report/` in a new
`/scratch/firenze/NN/benchmarks/ada-table-s2-*` campaign. Use
`runtime`, `input-recipe`, `benchmark`, and `report-recipe` as
the remote directory names. Keep the original
`/scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/comparator-inputs-a1`
read-only. Before the build, stage the three exact GitHub source archives
under their package names and regenerate the runtime controls manifest.
The archived manifest identifies the source archive bytes used in this
campaign. [Runtime build script](runtime/build.sbatch)

Run `build.sbatch` with the runtime recipe and the runtime results parent
directory, and run `verify-inputs.sbatch` with the campaign and original
input paths. Wait for both terminal verification receipts. Inside the
benchmark stage, record the runtime overlay hash and its file stamp in
`runtime-binding.tsv`. Format the stamp with
`TZ=UTC stat -Lc '%d:%i:%s:%y:%z'` and separate the hash and stamp with a
tab. Append its digest to `checksums.sha256`. Create empty `cases` and
`group-results` directories.

Use `group.sbatch CAMPAIGN VERIFIED_RUNTIME ORIGINAL_INPUTS` in Slurm.
Schedule COIL-20 group indices `0,2,5,6,10%4` first. Submit
`qualify.sbatch CAMPAIGN` after those tasks complete. It checks at least
one passing audited seed per qualification method. Submit the remaining
indices `1,3-4,7-9,11-153%8` after that check passes. Use the field
order and phase names in the [submission ledger](evidence/revision2/submission.tsv)
for `CAMPAIGN/submission.tsv`. Submit `report.sbatch CAMPAIGN` after
all three job IDs are terminal.

## Compare with the November baseline

The [November Table S2 replay](../../../provenance/runs/20261126-jss-ada-table-s2-long-fits-a1/manifest.md)
reproduces the earlier table, including its six single long observations.
The [terminal seed replay](../../../provenance/runs/20261126-jss-ada-cpu-terminal-a46/manifest.md)
supplies the archived seed clocks for the matched comparisons. Run its
`replay.sh --prepare-only` followed by
`report/prepare-comparison-baseline.py COMPANION VERIFIED EXPORT` to
regenerate the enriched per-seed comparison baseline.

The dependent report writes all plan dispositions, per-seed time, memory,
fit settings and output audits, and the method-cell table. It uses medians
of three passing audited seeds and identifies eligible single long fits.
The slowdown CSV matches seeds on the input and evaluation identities,
host CPU, worker count, timing scope, and KNN boundary. It flags a material
slowdown when the matched three-seed median increases by at least 20% and
one second and at least two matched seeds slow down. It also shows
underreplicated results, backend changes, time limits, memory limits, and
individual stage times. These are comparisons of the recorded workflows
with the two package builds. The original Ada image compiled bundled Faiss.
This rerun's CPU-only overlay links to the external Faiss library from the
same image's Conda environment. Treat timing differences as differences
between the measured builds and runtime configurations. The benchmark
receipts retain the distinction for the full cohort.

## Earlier external-Faiss submission

Ada jobs 1753855 and 1753856 installed and checked the source-locked
runtime and verified all eleven inputs. The first qualification array
1753859 stopped before any fit at the filesystem identity check. The
corrected campaign verifies the same hashes, inode, size, and timestamps
using an identity that works across shared filesystem mounts. The first
attempt receipts remain archived. The corrected COIL-20 qualification is
1753868, its audit is 1753869, the rest of the benchmark is 1753870, and
the dependent report is 1753871.

The [COIL-20 qualification](evidence/revision2/qualification/coil20-passes.tsv)
passed all 15 fits, releasing the full run. Its
[matched native timings](evidence/revision2/qualification/coil20-comparison.csv)
are interim results for COIL-20 alone. The other data sets require their
own terminal audits before interpretation.

[COIL-20 first-call diagnosis](diagnostics/coil20-first-call/README.md)
compares the two verified builds on the same four Ada cores. The six exact
KNN outputs share a digest. It records the first-call and native stage
timings separately.

The scheduler retired the 106 pending tasks in the earlier external-Faiss
array when the bundled replacement was staged. See the
[pending-task selection](bundled-faiss/evidence/superseded-pending-ids.txt)
and the separate list of active steps at that time. The original attempts
and their timings remain available under their recorded build.
