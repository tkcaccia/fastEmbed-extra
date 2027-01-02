# fastEmbed-extra

Benchmark code and replication evidence for the
[fastEmbedR R package](https://github.com/tkcaccia/fastEmbedR).

Start with the [benchmark guide](benchmarks/README.md) or the
[figure and table index](benchmarks/publication-benchmarks.csv). Each entry
points to its runbook, code, and recorded evidence. Run
`python3 -B benchmarks/check-publication-benchmarks.py --links` for
clickable paths to the indexed items.

## Reproduce results

- [Run the Section 4 flow18 example](benchmarks/worked-example-flow18/README.md)
  to download public input and reproduce the t-SNE and UMAP layouts.
- [Replay the retained figures and tables](manuscript/jss/replication/replay-map.md)
  with compact inputs. The replay guide specifies the required software
  and the original timing scope.
- [Run the generated-data CPU example](manuscript/jss/replication/README.md)
  on an ordinary workstation. The example pins gpuinfo, faissR and fastEmbedR
  and uses up to two CPU workers.
- [Acquire and prepare the research data](DATASETS.md). The workstation, Ada,
  and CUDA runbooks list their own hardware and resource requirements.
- [Read the numerical evidence audit](benchmarks/numerical-validation.md)
  for the verified archive values and the remaining provenance gaps.

The case ledgers identify package commits, inputs, fit scopes, and outcomes.
Current reruns keep separate receipts from the archived figures and tables.
The final article and supplement will be linked after the publication
benchmarks are verified.

[fastEmbedR reference manual](https://tkcaccia.github.io/fastEmbedR/reference/)

## Package checks

The [faissR test controller](tools/faissR-package-check/README.md) runs a
single source archive on configured Linux, macOS and Windows hosts. Python is
needed only on the computer coordinating these optional checks. Both R
packages can be installed and used without it.

## Earlier package examples

The [historical archive](archive/fastEmbedR-0.99.21/README.md) preserves
the former package examples, exploratory MNIST plots and development notes.
Use the benchmark index above to reproduce the manuscript results.
