# Eleven-data-set resident CPU timing and repetition policy

Ada audit job 1676093 completed on 25 November 2026 at 06:28 UTC.
Its export retains all 316 terminal records from the earlier audit and
adds 23 records. The prespecified sheet covers 462 fits with four
workers on Intel Xeon Gold 6442Y and the same qualified image.
R public calls and direct Python fits have separate timing panels.

The selected ledger contains 304 passing fits, 137 pending, eight
failed, four timed out and nine skipped under the one-hour repetition
rule. Fifty of 154 method and data-set groups have three passing
timings. Three FlowRepository groups have one eligible observation.

| FlowRepository method | Timing scope | Single fit (s) | Skipped repeats |
| --- | --- | ---: | ---: |
| openTSNE | Python direct fit | 5,318.263 | 2 |
| umap-learn | Python direct fit | 4,880.959 | 2 |
| uwot fast SGD | R public call | 3,881.990 | 2 |

## Scheduler disposition

Six FlowRepository seed-42 fits exceeded 3,600 seconds. Nine of their
remaining repetitions were pending without an allocation. Although
the cancellation command named nine elements, Slurm canceled the
whole 148–167 pending tail of array 1672486. The 11 unrelated elements
were requeued as array 1676081 with the original plan, image, input,
four-worker allocation and one-at-a-time limit. The new array waits
for the original array to finish. The running uwot repeat and the
completed repeats remain in the records. The scheduler receipt
identifies each intended skip and each restored task.

## Replay

Verify the export and reproduce the classified attempts, seed and
method ledgers and Figures S1–S3 from the companion root. The renderer
labels one-seed observations and preserves each failure and recall status.

~~~sh
run=communication/runs/20261125-jss-ada-comparator-figures-a8
(cd "$run" && sha256sum -c SHA256SUMS && sha256sum -c export-sha256.txt)
python3 -B benchmarks/linux/jss-memory-aware-20261124/report-ada-comparators.py \
  "$run/plan.tsv" regenerated-ada-figures \
  --validated-attempts "$run/validated-attempts.csv" \
  --slurm-accounting "$run/failures-slurm.txt" \
  --scheduler-repetition-policy "$run/scheduler-repetition-policy.txt" \
  --python-run comparator-fits-a2
~~~

[Seed ledger](seed-cases.csv) · [Method ledger](method-cells.csv) ·
[Terminal attempts](attempts.csv) · [Scheduler receipt](scheduler-repetition-policy.txt)
