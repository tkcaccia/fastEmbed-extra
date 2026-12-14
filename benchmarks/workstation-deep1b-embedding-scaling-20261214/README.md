# Workstation Deep1B t-SNE and UMAP scaling

This runner defines the six-size comparison on Linux and macOS.
The current Figures 2 and 3 report the measured five-size Mac cohort.
[Figure replay](../../manuscript/jss/replication/replay-map.md#size-and-resident-gpu-figures)

The runner uses the canonical ordered stride-ten Deep1B input. Prepare the shared little-endian float32 FBIN
once, using original one-based source row `10*r` for local row `r`.
The plan checks the dimensions, extent and hashes of all six prefixes.
Linux and macOS must use identical prefix hashes and independent
source-locked installs of the three packages in [source-lock.tsv](source-lock.tsv).
Keep features, graphs, output coordinates and private build caches outside Git.

| Variable | Levels |
| --- | --- |
| Number of observations | 1M, 2M, 5M, 10M, 20M, 50M |
| Linux optimizer | CPU (eight workers), CUDA (one GPU) |
| Apple Silicon optimizer | CPU (eight workers), Metal (one GPU) |
| Storage | Resident, file-backed |
| File-backed Linux limits | 16 GiB host RAM, 12 GiB CUDA VRAM |
| File-backed Apple limit | 28 GiB unified memory |
| Seeds | 42, 43 and 44, with one audited fit if the first successful fit exceeds one hour |

## Produce the fits

Install the exact locked commits of gpuinfo, faissR and fastEmbedR into one
isolated R library using the accelerator build for the site. Verify native
linkage, installed paths and GPU availability. Record the installed source
lock and the runtime hardware inventory. A failed installation or backend
mismatch stops that cohort.

Use the same site directory for plan generation, smoke and full run.
Run below with Python 3.10 or later, NumPy, R and the locked dependencies.

```sh
python3 linux-a1/plan.py linux "$DEEP1B_FBIN" "$SMOKE_PLAN" --smoke
python3 linux-a1/run.py "$SMOKE_PLAN" "$SMOKE_OUTPUT" "$LIBRARY" source-lock.tsv

python3 linux-a1/plan.py linux "$DEEP1B_FBIN" "$FULL_PLAN"
python3 linux-a1/run.py "$FULL_PLAN" "$FULL_OUTPUT" "$LIBRARY" source-lock.tsv --full
```

On Apple Silicon, substitute `mac-a1` and `mac`. Run only after the
source-locked smoke reproduces the intended CPU and Metal routes.
The frozen Linux runner uses the local CUDA lease specified in
`linux-a1/run.py`. For another workstation, bind that guard to the stable
lease file owned by that site and record the runner revision. Existing
results are always associated with their original executable hashes.

For each size, compute and independently audit a new rank-30 CAGRA
graph, with exact recall measured on 128 queries against the full reference
at that size. Reuse this graph across storage and optimizer routes and
apply the method-specific duplicate-aware corrections before fitting.
The t-SNE schedule uses perplexity 10, 250 early-exaggeration and 500
ordinary iterations. UMAP uses a fuzzy graph and 200 epochs. Timed fits
start at graph access and include preparation, initialization, optimization
and coordinate output. KNN and independent quality scoring have their own
clocks. The Linux a1 guard requires recall above target. The Mac runner
records descriptive fits from structurally verified below-target graphs
with an explicit recall flag.

## Audit and render

Copy only compact receipt records for the same matched campaigns. Keep
the subdirectory structure and original plan bytes. Retain `fit.log` and
`fit-plan.json` for failed resident workers. The report separately marks
confirmed native RAM admission refusals and measured hardware limits.

```sh
python3 report/render_figure_2_3.py \
    --campaign linux "$LINUX_PLAN" "$LINUX_RESULTS" \
    --campaign mac "$MAC_PLAN" "$MAC_RESULTS" \
    --accepted-renderer report/plot_style.py \
    --output "$NEW_REPORT_DIR"
```

The report requires the exact benchmark settings and graph identities,
the actual optimizer backend, effective CPU workers, a completed schedule,
terminal cleanup, and output and quality audits. With `--receipts-only`, a
verified coordinate seal can stand in for the large local layout.
The included plotting style uses the article's axes, type and marks. The default renderer waits for the complete terminal matrix.
The CSVs preserve measured time and memory, resource limits, failures,
and pending cases. The plotting code keeps sampled host RSS, sampled
CUDA device memory, and the complete macOS worker footprint distinct.

## Stage the completed publication update

Run the handoff from this benchmark directory in the current companion
checkout after both cohorts have terminal outcomes. Use a new sibling
directory for its output.

```sh
python3 -B report/prepare_jss_figures.py \
    --companion "$COMPANION" \
    --manuscript-source "$JSS_SOURCE" \
    --linux "$LINUX_PLAN" "$LINUX_RESULTS" \
    --mac "$MAC_PLAN" "$MAC_RESULTS" \
    --output "$NEW_HANDOFF_DIR" --receipts-only
```

`JSS_SOURCE` is the authoritative directory containing `results.tex`
and `replication/`. The public companion supplies the benchmark tools.
Omit this option when the full JSS source is in the companion checkout.
The handoff checks the two six-size cohorts and requires an eligible
measurement or a verified resource, admission or time limit for every configuration.
It stages the two figures, the LaTeX section, the compact receipts and
the required replication updates. The handoff and figure replay check that
both campaign locks match the published site-specific runner files. Use
`base-source-sha256.json` to verify
the files this overlay replaces before applying it to a clean copy.
Build both PDFs and refresh their page links with
`bash manuscript/jss/build.sh release`. The five-size recordings remain
available as archival evidence.
