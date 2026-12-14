# Ada Table S2 and Figures 4, 5 and S2

This local preparation uses the published bundled-Faiss Ada recipe
and the original 11 data sets, 14 method configurations and 462 planned
seed assignments. Each fit requests four bound physical CPU cores and
64,000 MiB. It applies the original 7,200-second fit limit, 20-minute
setup and audit limits, and single-observation rule for a passing first
fit over one hour. The retained t-SNE comparison uses 250 early and 750
ordinary iterations. Embedding clocks include the public caller's
neighbor work under the original comparison protocol.

## Macosko retina admission

The baseline runner received all nine Macosko fastEmbedR worker failures
before optimization. HNSW measured 0.992057–0.992318 in its pilot, above
the selected 0.99 target and below its stricter 0.992929 safety margin.
The source-locked comparator invokes the same public matrix-input t-SNE,
fuzzy UMAP and binary UMAP calls. It uses faissR's existing reporting option
to retrieve the native result after a margin miss. The timed public call
still builds and searches its own HNSW index. The callback rejects a native
pilot result below 0.99 before the optimizer.

The retained reference uses the exact normalized 44,808 by 50 float32
input, with SHA-256
`0947f2f999e286dbbe90b9b7a82946b79ee23566652a34e1aa0406bae22843ac`.
The existing independent double-precision Euclidean reference covers 512
held-out queries over all 44,808 rows. The helper captures only the queried
IDs from the timed call before duplicate-aware repair and verifies that the
original pilot and held-out row sets are disjoint. The timed fit includes that
small capture. Exact recall scoring and whole-layout validation occur after
it. Both 256-query halves must average at least 0.99. An audit miss keeps
its raw outcome and stays outside passing timing summaries.

The qualifier requires all nine Macosko fits and complete layout and KNN
receipts before releasing the remaining matrix. The five existing
COIL-20 qualification groups still run in that first array. The actual
source changes are limited to the comparator recipe and its reporting.

## Prepare from verified sources

Before starting another cohort, resolve the three official GitHub
`main` commits. Use the source lock from the completed fit receipts to
replay an existing cohort. The gpuinfo and faissR pins in this recipe are
`a1122acf1cdf59c2fb2e19283353f3231d85bde3` and
`2952e37af1003c66161347ef44d47ca186b30502`. Reconcile the runtime source
lock if either package has advanced.

```sh
python3 -B prepare.py /absolute/verified/companion/checkout \
  /absolute/new/local/stage --fastembedr-commit "$VERIFIED_FASTEMBEDR_MAIN"
```

Prepare the three named package source archives according to the existing
`bundled-faiss` recipe. Add them to the staged `runtime/` directory and
regenerate its `controls.sha256` with the archives included. Preserve
the immutable original comparison base image and its recorded digest.
The existing Slurm build produces a new read-only CPU package overlay
and verifies that faissR links neither external Faiss nor MKL. The
candidate runtime must pass verification before comparator submission.

Use a fresh campaign directory under the established
`/scratch/firenze/NN/benchmarks/ada-table-s2-bundled-*` prefix. Verify
at least 1 GiB of scratch quota headroom before transferring or building.
The input verification job reads the original files in place. Perform
image build, large input verification and every scientific measurement
inside Ada allocations. The existing submit helper on the login node
checks only small control receipts before scheduling.

The first array has group IDs `0,2,5,6,10,142,145,146`. The remaining
array covers `1,3-4,7-9,11-141,143-144,147-153`. The dependent report
uses the untouched baseline timing comparisons and includes measured
recall and observed limitations. The older nine failed receipts,
published figures and existing scheduler jobs remain independent.

## Reproduce the frozen A3 launch bindings

Use the existing A3 source lock for the cohort submitted on 14 December
2026. Ada fit jobs 1758227 and 1758229 used the read-only A2 package
overlay built by job 1758195 and the inputs audited by job 1758197.
The source lock is fastEmbedR `d6489386a9123960caca9f3171040eae0b594762`
with the faissR and gpuinfo commits listed above. The original SIF
digest is `15b600745f2ed6faba08ac0ade385ba718c54c4480e99d8bc2eefb75e2eade50`.

```sh
python3 -B prepare.py /absolute/verified/companion/checkout \
  /absolute/new/local/a3-stage --replay-a3
(cd /absolute/new/local/a3-stage && \
  sha256sum --check --strict /absolute/recipe/directory/a3-replay.sha256)
```

The replay verifies the exact A3 fit and submission scripts, the A2
build settings, and the historical report baseline from the audited
receipts. This option produces local files for reproduction and review.
The historical launch scripts contain their original scratch paths.
Use the fresh-cohort recipe above to prepare a new benchmark output.

## Reproduce the bounded A4 rerun

The [A4 release recipe](a4/README.md) reproduces the exact current Ada CPU
deployment from these A3 controls. It binds the new package overlay and
admits the same complete benchmark in bounded Slurm windows.

## R library selection

`prepare.py` stages the R library setup used in the qualified rerun. The
R launcher initializes the read-only overlay inside the Ada container,
checks the package lock, and resolves all three packages from that overlay
before entering the timed fit. The R and Python timer boundaries are unchanged.

Keep `input-recipe/baseline-cases.csv` with the staged report recipe. The
collector uses the complete historical 462-row ledger to flag timing changes
on matches with the same input, four bound cores, and fit scope.
