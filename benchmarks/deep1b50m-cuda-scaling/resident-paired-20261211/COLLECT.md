# Collect the Figure 4 receipts

Run the collector with the authenticated Hugging Face Python environment. Use a fresh local snapshot directory for each check. The collector reads the allocation plans and submission logs in `jobs-*/`, checks the exact provider jobs, and retrieves the small receipts from their versioned output prefixes. It does not modify jobs or bucket contents.

```bash
snapshot="receipts-$(date -u +%Y%m%dT%H%M%SZ)"
~/.venvs/fastembedr-hf/bin/python -B collect-receipts.py "$snapshot"
```

The collector uses each allocation's full runner archive SHA-256. Keep every referenced `.tar`, `jobs-*/budget.json`, reviewed job spec, and submission log together. A different allocation can use a different archive. The provider image, command, flavor, owner, labels and mounts must match the reviewed spec. The published protocol, source lock, checksum manifest, and input receipt must match the sealed archive and the full-run input. Completed and partially completed jobs can contribute cells after worker cleanup and the cell-level audits pass.

A snapshot contains `collection.json`, a separate folder under `attempts/` for every submitted provider job, and one report-facing folder per planned allocation. Review `provider.json` in each folder for provider state, artifact state, checksum bindings, and eligibility. Queued and running jobs are checked through provider metadata alone. A canceled or timed-out job remains distinguishable from a terminal job with no receipts. The download only requests allowlisted receipts of at most 256 KiB each. Layouts, KNN payloads, runtime archives, and raw telemetry remain in their original storage.

## Recovery when a completed job has no terminal receipt

The collector can recover the run status for the reviewed NVIDIA driver when Hugging Face verifies the job reached `COMPLETED` and the original `terminal.json` is absent. It checks the archive and the exact launcher, driver, scoring, worker and reference bytes. That sealed driver exits successfully only after all planned full methods pass the independent checks and release their workers and GPU contexts. Recovery also requires every full method's surviving result and passing attempt, including device participation, timings and memory samples. It verifies the full shape and checksum, and recomputes exact KNN recall from the sealed reference and retained neighbors.

The collector writes `recovered-terminal.json` as a separate derived record. `provider.json` identifies it with `terminal_receipt` and `terminal_evidence=provider_exit_recovery`. Ordinary runs use `terminal_receipt=terminal.json` with `terminal_evidence=direct`. A recovered layout's row count and checksum come from the surviving worker receipt. The runner's exit establishes that its independent check completed. Missing numerical quality fields remain unavailable, and the recovery does not check whether a complete layout persists in the bucket.

## Native terminal logs and the RTX one-card retry

The native v3 and v4 drivers log the terminal fields and SHA-256 after writing the terminal file. When the bucket loses that file, the collector checks the sealed driver and runtime launch, fetches the compact records directly from the authenticated Jobs API, and reconstructs the exact bytes in `logged-terminal.json`. Its SHA-256 must match the logged digest. The original provider stage and recorded final cleanup must agree. Full layout audits logged by the same driver can restore quantitative quality values in separate `logged-quality.json` files when the direct quality files are absent. Each layout's saved worker checksum, coordinate extent and resource receipt must agree with the logged result. `native-log-proof.json` binds the log, terminal, source and per-method receipts. `provider.json` uses `terminal_evidence=provider_log_replay`.

The older native RTX one-card v2 allocation ended with a UMAP failure. Its code did not log the terminal. The collector authenticates the surviving per-worker release records and full output audits in `worker-scope-proof.json`. This record carries `worker_audited_partial_allocation` and attests only to the KNN, PCA and t-SNE workers. It does not establish final allocation cleanup, independent numerical layout quality, or durable layouts. After a successful v4 KNN and UMAP retry is selected, the collector checks matching source locks, frozen input, CPU count and GPU configuration. It publishes the original v2 PCA and t-SNE job references in `collection.json` under `worker_scope_methods`, plus a separate `worker-scope-join.json`. The join records each runtime digest and the original t-SNE graph checksums. Existing attempts and their artifacts are preserved.

## NVIDIA single-RTX t-SNE retry

Keep the original one-card NVIDIA allocation selected for KNN, PCA and UMAP. Its source-locked companion retry contributes only the t-SNE case after full KNN and exact-reference recall pass. The collector checks the actual RTX model, the identical NVIDIA numerical worker and container image, the exact full input and row selections, and final cleanup. A complete layout requires its finite row audit, checksum and authenticated quality scores. A verified CUDA allocation error produces `cuda_memory_limit` with unavailable timing and memory fields.

The companion attempt retains `rtx-tsne-proof.json` and the authenticated log excerpts. The selected allocation receives `rtx-tsne-join.json` and a `tsne_retry` entry in `collection.json`. The entry records the different job ID and immutable proof checksum. The failed launcher attempt is archived separately. The submission index covers the RTX PRO 6000 figure allocations.

If a case has more than one versioned submission, inspect the receipt folders and select the intended job explicitly in a fresh snapshot. This preserves both attempts and avoids substituting one silently. Jobs that write to the same output prefix cannot be bound independently and are withheld.

```bash
~/.venvs/fastembedr-hf/bin/python -B collect-receipts.py "${snapshot}-selected" \
  --select 'native-rtx-pro-6000-g1=PROVIDER_JOB_ID'
```

Use the selected snapshot with the existing report generator. Keep exploratory reports beside the snapshots. Promote the manuscript Figure 4 only after reviewing the audited scaling results and explaining any missing cells.

```bash
python3 -B report.py "$snapshot" "$snapshot/figure4-draft"
python3 -B test-collect-receipts.py -v
```
