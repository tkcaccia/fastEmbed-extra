# Verify Supplementary Table S7

The table reports resident t-SNE and UMAP on Intel Xeon Gold 6442Y with
the same supplied 30-neighbor graph across cores within each data set.
Two original Ada campaigns provide the reported values.

| Campaign | Data sets | fastEmbedR | faissR |
| --- | --- | --- | --- |
| `core-sweep-main-0e04cca-a1` | COIL-20, MNIST, flow18, ImageNet, Deep1B 10M | `0e04cca530fb4ce770fcc4b8f606fe7ef045d3f7` | `e2599802c85e1ae9dddd36b6dc011b5dd329e2cb` |
| `ada-scaling-extension-e4c56cd-a1` | USPS, Fashion-MNIST, MetRef, Macosko retina, Tabula Muris, mass41 | `e4c56cd18c85ef09376966c435b1bdc88bc166ed` | `df25c324fe6a5b09ea1097b60584d3f84d7aff92` |

Both used gpuinfo `a1122acf1cdf59c2fb2e19283353f3231d85bde3`.
The archive keeps the original fit, source, input, graph, allocation and
repetition-policy records. It contains 588 passing fits and six skipped
repetitions from the one-hour rule. The archive supports 396 timings and host RSS values.
The current table adds all 54 verified FlowRepository fits from the same
extension campaign. Its [derived case records](flowrepository-evidence.json)
and [18 group medians](flowrepository-medians.csv) support the 36 new values.
The displayed table now contains 432 timing and RSS values.
The later expanded [Ada campaign](../../../../../benchmarks/linux/ada-resident-s10-20261211/README.md)
has its own timing boundary and source identity.

Use the checked-in source-page extract, or pass the path to the earlier
36-page supplement. The
replay verifies the archive, rebuilds the case summaries with the original
[CPU sweep summarizer](../../../../../benchmarks/linux/jss-memory-aware-20261124/summarize-ada-sweep.py),
and matches the printed values and footnotes. It requires Python 3,
Poppler, and tar with xz support.

```sh
bash replay.sh
```

The recorded CPU and resident settings are replayed in metadata only.
The [Ada benchmark recipes](../../../../../benchmarks/linux/jss-memory-aware-20261124/README.md)
describe the Slurm workers and input preparation for a new execution.
