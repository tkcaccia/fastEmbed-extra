# Corrected retina fits and remaining Table S2 retries

Table S2 and Figures S2–S3 mark three Macosko retina groups with `C`.
They use the [separately verified corrected image](../20261125-jss-ada-retina-comparator-verified-a1/manifest.md)
and the original feature and evaluation rows. Each group has three
audited resident public fits with four bound cores and 62.50 GiB of
allocated RAM. All used the corrected image for all three seeds.
Independent 512-query audits on the graphs consumed by the timed fits
passed the 0.99 half-sample criterion. Their medians are 30.296 seconds
for t-SNE, 15.981 seconds for UMAP and 40.269 seconds for binary UMAP.
The original failures remain in the attempt ledger and count beside
the corrected medians.

The result now has 371 passing fits within the two-hour budget, 89
three-seed medians and three single-fit times. The latest legacy queue
comparison identified two pending entries whose original Slurm jobs
had failed with signal 9 before writing a terminal receipt.

| Original allocation | Fit | Revised two-hour job |
| --- | --- | --- |
| `1671664_256` | ImageNet FIt-SNE, seed 42 | `1680716_256` |
| `1673234_375` | mass41 scikit-learn t-SNE, seed 44 | `1680716_375` |

The [scheduler export](scheduler.tsv) records the original failures and
the two new assignments. Both original attempts have a 62.50 GiB
allocation. The cause of either signal remains undetermined in their
receipts. Both retries use the revised 7,200-second fit watchdog and
the same limits as the earlier flow18 retry `1680518_207`.

## Replay

```sh
run=communication/runs/20261125-jss-ada-comparator-corrected-retina-a15
prior=communication/runs/20261125-jss-ada-comparator-figures-a8
ctl=benchmarks/linux/jss-memory-aware-20261124
work=$(mktemp -d)
(cd "$run" && sha256sum -c SHA256SUMS)
tar -xzf "$run/legacy-gap-receipts.tar.gz" -C "$work"
python3 -B "$run/prepare-ledgers.py" "$work" "$work/ledger"
MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl" python3 -B "$ctl/report-ada-comparators.py" \
    "$prior/plan.tsv" "$work/replayed" --validated-attempts "$work/ledger/validated-attempts.csv" \
    --slurm-accounting "$work/ledger/classification-slurm.tsv" \
    --scheduler-repetition-policy "$prior/scheduler-repetition-policy.txt" \
    --corrected-attempts "$work/ledger/corrected-attempts.csv" \
    --python-run comparator-fits-a2 --manuscript --memory-limit-mib 64000 --fit-limit-seconds 7200
cmp "$run/replayed-table.tex" "$work/replayed/cpu-runtime-table.tex"
cmp "$run/method-cells.csv" "$work/replayed/method-cells.csv"
for method in tsne umap; do
    cmp "manuscript/jss/figures/ada_cpu_runtime_${method}_20261125_a15.pdf" \
        "$work/replayed/cpu-runtime-$method.pdf"
done
```
