# Ada resident t-SNE and UMAP core-count replay

The replay covers the 12 inputs in the published CPU scaling tables
and uses the nine physical-core bindings of 1, 2, 4, 8, 12, 16, 24, 32 and 40.
`cases.tsv` enumerates 108 allocation groups and the requested memory and wall
time. Each group has two methods and up to three seeds. Deep1B 10M reserves
40 CPUs for every binding. FlowRepository retains the original allocation
floor of eight CPUs. The worker uses Slurm binding and validates the number of
physical cores from the assigned CPU IDs.

`inputs.tsv` binds each existing raw float32 input and archived resident
rank-30 graph by SHA-256. The graph identity covers the manifest and the RDS
payload. `ada-input-stat.ndjson` records an Ada-login, read-only extent and
small-manifest check. Compute jobs validate payload digests before timing.
Feature data enters an R float32 object outside the timer. The complete fit
timer includes reading the original resident KNN RDS, duplicate-aware
neighbor preparation, affinity or fuzzy graph construction, initialization
and optimization. KNN construction and the bounded post-fit quality audit
are outside the timer. t-SNE retains perplexity 10, support 30 and 250 plus
500 iterations. UMAP uses the native fuzzy graph and default epoch schedule.

Each group uses seeds 42, 43 and 44. Schedule the seed-42 tasks before their
repeats so the first passing fit can determine whether the other two seeds
are needed. A seed-42 full time above one hour produces explicit skip
receipts for the repeats. A completed three-seed group reports its median.
A fit that invokes the one-hour rule is listed as a single observation.
Fits retain an optimizer worker count, source/runtime identities, native
stage timings, Slurm accounting, process peak RSS and a structural audit.
Full embeddings are checked in memory and kept out of the retained receipts.
Only finite complete coordinates can pass; neighbor recall is reported
separately from the embedding audit.

## Runtime binding and launch prerequisites

- Use only the Ada CPU account `immunology` and partition `ada`. Confirm the
  available project quota before staging, including image, overlay and run
  logs. No new runtime or job was allocated for this prepared replay.
- Build and verify a fresh Ada CPU Singularity runtime from the exact
  approved Git commits of gpuinfo, faissR and fastEmbedR under the current
  companion guide. Use the same bundled-Faiss runtime that qualifies Table
  S2, built once at its `runtime-results/build-<job>` path with
  `TZ=Africa/Johannesburg` and `LC_ALL=C` explicitly set in the Slurm job
  environment. Keep the original verified base image, the compute-node
  image checksum, an immutable `runtime-overlay.img`, and a
  `/opt/fer-ada-latest/library` in the overlay. Keep terminal, source-lock,
  image identity and runtime checksum receipts.
- The top-level run directory must contain a copy of the approved
  `source-lock.tsv` and `runtime-binding.tsv`. The latter has one
  tab-delimited line with the verified overlay SHA-256 and the overlay stat
  stamp from `TZ=UTC stat -Lc '%d:%i:%s:%y:%z'`. The scheduler verifies both
  runtime identities and the controls digest before any fit. Both recorded
  filesystem stamps compare inode, size and file times across the shared
  filesystem. Their node-local mount device numbers may differ. The
  unchanged Table S2 launcher writes a compatible overlay binding that can
  be copied byte-for-byte to this run's root. Paths for the
  run, controls, inputs, and verified runtime belong under
  `/scratch/firenze/NN/`.
- Preview before submitting. The launcher queues one independent chain for
  Deep1B 10M and another for the remaining datasets. Each chain runs at
  most one task at a time. It starts with the one-core and 40-core
  bindings. Seed-42 slots 0 and 3 finish before the repeats are eligible.
  The default window holds up to 30 allocation groups and checks the
  current Ada job limit before selecting the window.
- Continue the same run as submission slots open. The ledger records the
  submitted groups, their preceding arrays and actual Slurm dependencies.
  An incomplete ledger or ambiguous previous job state stops submission
  for review.

```sh
bash submit-ada-sweep.sh --preview "$controls" "$runtime" "$run"
bash submit-ada-sweep.sh --submit "$controls" "$runtime" "$run"
bash submit-ada-sweep.sh --continue "$controls" "$runtime" "$run"
```

## Summarizing verified results

Use the [terminal publication renderer](publication/README.md) to regenerate
the two manuscript tables from a complete audited sweep. The renderer
checks all 648 scheduler tasks and generates the tables, dispositions, and
worker audit in a new directory.

Run `python3 ada_accounting.py "$run"` on the login node. It queries only
the tracked array IDs and refreshes compact `<run>/<dataset>/slurm-raw.tsv`
snapshots without reading input or fit payloads. The summary uses the
array ID and task slot from this table to recognise timeouts, out-of-memory
terminations and cancellations even when the worker had no chance to
write a receipt.
Pass `--call-rss --native-workers` to `summarize-ada-sweep.py` for each
dataset. It produces cell-level results and grouped summaries in a new
directory. For inputs above 50,000 rows it requires the native optimizer
team to equal the physical binding, then calculates speedup against one
bound core with matching data, graph, base image, exact package pins,
overlay digest and CPU model. Each passing case retains the verified
runtime binding and source lock. Single long fits report their measured
RSS alongside time, with the repetition disposition preserved. Efficiency
is speedup divided by bound cores or actual native optimizer workers. No
ratio is reported without a matching passing baseline. A case with a slower
result still remains in the output.
