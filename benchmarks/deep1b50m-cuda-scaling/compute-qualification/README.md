# Resident multi-GPU compute qualification

See the [new local qualification results](LOCAL-RESULTS.md) for the candidate changes.

This is a correctness and work-distribution check before repeating Figure 6.
The [11 December supplied-start measurements](../resident-paired-20261211/ANALYSIS.md)
use Deep1B 50M and full schedules. The short checks here cannot replace them.
Use a candidate build of both packages. Version strings alone cannot identify
the native implementation. Record both base commits, the actual source hashes,
the runtime receipt and the test-script hashes.

See the [four-GPU results, matched controls and limitations](FOUR-GPU.md).
These runs use the package sources identified in their build receipts.
Place `protocol.R` in the working directory for every R worker.
The current smoke test uses the automatic CUDA graph builder and checks
that the fresh fit reuses the graph on the devices. Run it with enough
free GPU memory for that route. The version check accepts equivalent R
version labels `0.2` and `0.2.0`. Use the recorded source hashes to
distinguish builds.

## Input and checks

Use the first 131,075 vectors of the same stride-10 Deep1B file for every
case. The eight-byte little-endian fbin header gives the number of rows and 96
features. The SHA-256 for the 50,332,800 payload bytes after that header is
`5ae5184bca64946005459287ae83b9c113cdd9b155524ff988da71e3b1103644`.
The unequal tail exercises partial tiles, batches and device partitions.

Run the following checks in this directory. Use new output paths on every run.
The CPU reference check uses 256 fixed queries, checks the first 16 against
a second distance calculation and rejects an invalid last row. The monitor
tests simulate hardware inventory, overlapping memory peaks and timeouts.
Neither check measures GPU performance.

```sh
python3 -B -m unittest test_monitor
Rscript --vanilla smoke.R "$INPUT" 131075 host "$OUTPUT/host"
```

## CUDA validation

Use an exclusive allocation. Build the [pinned runtime](runtime/README.md)
before GPU allocation. Verify the runtime, runner and input bytes before
executing the check. The following command assumes the runtime and runner are
mounted read-only and the results directory is writable. The monitor records
the worker's sampled process RSS and the cards' total memory usage and
utilization. It refuses to start on a busy GPU. It checks that GPU contexts
have cleared after the worker exits. It never kills a pre-existing process.

```sh
set -euo pipefail
cd /runner
test "$(dd if="$INPUT" iflag=skip_bytes,count_bytes bs=4M skip=8 count=50332800 status=none | sha256sum | cut -d' ' -f1)" = 5ae5184bca64946005459287ae83b9c113cdd9b155524ff988da71e3b1103644
python3 -B /runner/monitor.py --cards 2 --timeout 1200 --out "$OUTPUT/monitor" -- \
  bash /runner/restore.sh /runtime "$RECEIPT_SHA" "$SOURCE_SHA" \
  /runner/smoke.R "$INPUT" 131075 2 "$OUTPUT/metrics"
```

In an already verified one-card local library, the worker can instead be
`Rscript --vanilla smoke.R "$INPUT" 131075 1 "$OUTPUT/metrics"`.
The single-card result alone cannot qualify communication or scaling.

- KNN uses CAGRA with NN-descent, 30 neighbors, search width 4, a queue of
  384 candidates, degrees 32 and 64, and batches of 4,096. Compare the
  one-card call with two reference shards and two replicas. Verify query
  counts, the number of index builds, valid neighbors and exact recall@30
  for each of two 128-query groups. Replication is included in elapsed time.
  Review both scores against 0.99 and the control before promotion.
- PCA computes a rank-two projection. Check device row totals, scores
  against the CPU matrix product and agreement of the loading subspaces.
- Both embeddings reuse the one-card graph. The embedding clocks exclude KNN.
  The two-step t-SNE test uses 30 neighbors and perplexity 30, with the
  same initial coordinates and no early exaggeration. Compare displacement
  and per-device attraction counts against a single global update.
- UMAP runs five epochs per case. Compare device counts separately within
  the supplied-start and fresh-start cases. The first includes host graph
  preparation and uses a common supplied layout, as in the 11 December study. The second
  builds the fuzzy graph from KNN on CUDA and initializes it with graph
  diffusion. Require exactly one bandwidth solve per row and a retained
  graph. Times from these two different workflows are not interchangeable.
- PCA subspace and score relative errors must be below 0.0001. The short
  embedding agreement check uses relative L2 below 0.001. Check graph
  neighborhood preservation separately. Passing these checks says nothing
  about convergence of the full schedules.

Do not add overlapping stage times or sum per-card peaks. Very short stages
can have no valid samples. The observer omits utilization for stages shorter
than two seconds or with fewer than four samples. A speed claim requires
separate matched, warmed, full-size fits of the previous and candidate builds
with audited memory and quality. A single run in fixed order includes CUDA
startup effects and is insufficient for such a claim. Preserve each failure.

## Warm one-versus-two GPU comparison

The two-card pilot runs `warm.R` from this directory, with `smoke.R` and `protocol.R` in the
same directory. Use the source-locked runtime above. Stage exactly the first
1,000,000 rows of the same fbin file, retaining its eight-byte header. Verify
the SHA-256 of the 384,000,000 data bytes after the header against
`ae1fcd3870e3bd244f6cc4c3d0a0ec5bbedaac76e1ad2bd1d52c2ed73a0442e6`.
The output directory must be new.

```sh
python3 -B monitor.py --cards 2 --timeout 1200 --out records/monitor -- \
  bash runtime/restore.sh /runtime "$RECEIPT_SHA" "$SOURCE_SHA" \
  warm.R "$INPUT" 131075 2 records/metrics
python3 -B analyze-warm.py records > timing-audit.json
```

The first 131,075 rows exercise the correctness checks above. The next
three rounds use one million rows. The KNN order rotates between rounds.
The one- and two-device embedding order reverses on the second round.
Compare median elapsed time over the three rounds for each method. Retain
each observation, the two independent recall groups and all error checks.
PCA computes two scores per row. Each t-SNE test uses two updates and each
UMAP test uses five epochs. These short runs include fixed preparation
costs and cannot estimate a full optimization from the ratio of times.
The final small fixtures check weighted and uniform t-SNE and reverse the
UMAP device order in two and three dimensions. Require the entire worker to
exit successfully, including these fixtures. Inspect the audit status even
when the provider marks a job complete.

See [the paired measurements and limitations](RESULTS.md) for the first
two-card run. When output must be copied to mounted storage, use
`publish_worker.py` to run the foreground monitor and verify the archive.
Pass a fresh destination, require `metrics/complete.json` and
`metrics/warm-complete.json`, and supply the monitor command after `--`.
Review the stored worker exit status and numerical audit independently.

## Four-card Deep1B experiment

Build the [pinned runtime](runtime/README.md) with `--local-steps` for this
experiment. The local-update diagnostic needs the verified `local-step`
executable and its source manifest in the runtime. Use the full input or
a prefix with the original eight-byte header and the first million rows.

Stage the scripts from a trusted checkout before allocating a GPU. The
following step runs offline and requires no input data. It creates a new
directory, verifies all 20 files against their sources, and prints the
SHA-256 of `SHA256SUMS` on the last line. Keep that digest independently.
The bundle includes the matched-quality worker, the local-update diagnostic
and the [KNN planner checks](planner-check/README.md). It uses the corrected
planner audit, which calls `base::sweep()` for distances and records each
fit before checking the distribution plan.

```sh
set -euo pipefail
bash stage-four.sh "$RUNNER_DIR"
```

Copy that directory to a fresh writable location in an exclusive allocation.
Set `RUNNER_SHA` to the recorded digest and use absolute paths for the input,
runtime and new output directory. Verify the bundle before starting the worker.

```sh
set -euo pipefail
cd "$RUNNER_DIR"
printf '%s  SHA256SUMS\n' "$RUNNER_SHA" | sha256sum --strict -c -
sha256sum --strict -c SHA256SUMS
python3 -Bu publish_worker.py "$OUTPUT" \
  --require check/complete.json --require full/complete.json \
  --require full-monitor/resource-audit.json --require scores.json \
  --require local/verified.json --require local/complete.json \
  --require local-prep/graph.sha256 --require planner-audit.json \
  --require quality/quality.json --require quality/SHA256SUMS \
  -- timeout -k 15 1950 bash paired-worker.sh "$INPUT" "$RUNTIME" \
      "$RECEIPT_SHA" "$SOURCE_SHA"
```

The R worker checks the small uneven partitions before the 1M fits. It
saves one audited rank-30 CAGRA result for all embeddings and the quality
replay. The other KNN calls measure distribution strategies only. The
study scores 15 full layouts on a fixed 2,000-row panel. Each GPU count has
one observation. Use the same GPU model, package snapshots and grid size
within a comparison. Keep the numerical checks separate from timing.

Validate the publisher's SHA-256 against the terminal log, extract the
verified archive into a fresh folder alongside `job-status.json`, `sha256`
and `observations.tar.gz`, and run `python3 -B audit_scale.py FOLDER` here.
The job status must include flavor and status. Put the source plan in the
parent folder for source verification. Inspect the JSON field `passed`
and retain the records even if the provider and scientific statuses differ.

## Single-GPU follow-up

The follow-up compares the coordinated and ordinary CUDA optimizer on the
same prepared graph after the exact-unit correction. Give it the same
float32 starting layout used by the cloud run. Use NumPy 2.2.6 and SciPy
1.15.3 for the local scorer. Check output fingerprints before comparing
different machines. CAGRA results may differ between builds.

```sh
export PYTHONPATH="$PWD/../quality-matched"
export UMAP_START="$OUTPUT/start.f32"
python3 -Bs score_scale.py start "$INPUT" 1000000 "$UMAP_START"
python3 -B monitor.py --out "$OUTPUT/monitor" --cards 1 --timeout 270 -- \
  Rscript --vanilla optimizer-control.R "$INPUT" 1000000 1 "$OUTPUT/fits"
python3 -Bs score_control.py "$INPUT" "$UMAP_START" "$OUTPUT/fits"
```

Run the R process with the package library configured and BLAS limited
to one worker. Input and start generation, CAGRA, fuzzy graph construction
and output writing are outside the optimizer timer. Changing the optimizer
also changes the random sample generator and update order. This comparison
alone cannot determine the effect of a single kernel detail.

For the graph-builder parity test, run `builder-parity.R` twice against
the same local KNN output. Select the installed package via `R_LIBS` in
two fresh processes. Use the cloud candidate first and the unit-weight fix
second. Supply an empty directory via `FLOAT_EPOCH_DIR` only on the second
call to add the 200-epoch float32 controls. All runs require a free device.

```sh
R_LIBS="$CLOUD_LIB:$R_LIBS" Rscript --vanilla builder-parity.R \
  "$OUTPUT/fits" "$UMAP_START" "$OUTPUT/before.json"
mkdir "$OUTPUT/float"
R_LIBS="$LOCAL_LIB:$R_LIBS" FLOAT_EPOCH_DIR="$OUTPUT/float" \
  Rscript --vanilla builder-parity.R "$OUTPUT/fits" "$UMAP_START" \
    "$OUTPUT/after.json"
python3 -Bs score_float.py "$INPUT" "$UMAP_START" "$OUTPUT/fits" "$OUTPUT/float"
```

The historical edge-motion probe failed to improve neighborhood
preservation and was discarded. It is outside the reproducible comparison.
See [Figure 6](../../../manuscript/jss/replication/figure6-current/README.md)
for the scaling measurements and the initialization used by each method.
