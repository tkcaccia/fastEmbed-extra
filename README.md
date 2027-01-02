# fastEmbed-extra

Benchmark code and replication evidence for the
[fastEmbedR R package](https://github.com/tkcaccia/fastEmbedR).

Browse the [reproduction guide](https://tkcaccia.github.io/fastEmbed-extra/)
to find the protocol, code and evidence for each figure and table in the main
article and supplement. Each study link points to a specific Git revision.
The [benchmark guide](benchmarks/README.md) and
[figure and table index](benchmarks/publication-benchmarks.csv) are also
available in this repository.

## Reproduce results

- [Run the Section 4 flow18 example](benchmarks/worked-example-flow18/README.md)
  to download public input and reproduce the t-SNE and UMAP layouts.
- [Rebuild Figures 1–5, S2 and S3](benchmarks/publication-20270102/README.md)
  from the published summaries and density counts. This reproduces the
  plots without downloading individual observations or repeating a fit.
- [Check Figure 6](manuscript/jss/replication/figure6-current/README.md)
  against the GPU timings, quality measurements and recorded failures.
  To check the software separately, run
  `python3 tools/verify-figure6-sources.py /path/to/faissR /path/to/fastEmbedR`
  with full local clones on `main`. Five of the eight source trees match
  public commits. For the other three, the script verifies the base
  revisions and identifies the missing historical patches. Researchers
  with those patches can supply their directory as a third argument.
  The script checks each patch against the recorded SHA-256 digest and
  reconstructs the tested tree in a temporary Git repository. Plot
  reproduction uses the published measurements and requires no patches.
- [Replay the retained figures and tables](manuscript/jss/replication/replay-map.md)
  with compact inputs. The replay guide specifies the required software
  and the original timing scope.
- [Run the generated-data CPU example](manuscript/jss/replication/README.md)
  on an ordinary workstation. The guide identifies the tested
  faissR and fastEmbedR versions. The example uses up to two CPU workers.
- [Acquire and prepare the research data](DATASETS.md). The workstation, Ada,
  and CUDA runbooks list their own hardware and resource requirements.
- [Read the numerical evidence audit](benchmarks/numerical-validation.md)
  for the verified archive values and the remaining provenance gaps.

The case ledgers identify package commits, inputs, fit scopes, and outcomes.
Current reruns keep separate receipts from the archived figures and tables.
The final article and supplement will be linked after the publication
benchmarks are verified.

[fastEmbedR reference manual](https://tkcaccia.github.io/fastEmbedR/reference/)

## Build the reproduction guide

From a clean checkout, use Git and Python 3.10 or later. No packages or
network access are needed. Choose a new or empty output directory.

```sh
python3 -B benchmarks/publication-20270102/verify.py
python3 -B tools/build-replication-site.py --output ../replication-site
python3 -B tools/test-replication-site.py
```

Open `../replication-site/index.html` locally. The builder checks the
[benchmark map](benchmarks/publication-benchmarks.csv) against the
[publication index](manuscript/jss/replication/publication-index.csv)
and verifies that linked study files exist at the checked-out commit.
Only the generated HTML and stylesheet belong on the site. The checks
do not run the benchmarks or confirm new numerical results.

## Package checks

The [faissR test controller](tools/faissR-package-check/README.md) runs a
single source archive on configured Linux, macOS and Windows hosts. Python is
needed only on the computer coordinating these optional checks. Both R
packages can be installed and used without it.

## Earlier package examples

The [historical archive](archive/fastEmbedR-0.99.21/README.md) preserves
the former package examples, exploratory MNIST plots and development notes.
Use the benchmark index above to reproduce the manuscript results.
